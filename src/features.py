"""Diagnostic feature extraction for Looped Language Models (Ouro).

Implements three leakage-free feature groups computed strictly at depth k
using only hidden states z_0..z_k and per-step logits p_1..p_k (never k+1):

1. Geometric Features:
   - Update norm: ||Δz_k||_2
   - Relative update norm: ||Δz_k||_2 / ||z_{k-1}||_2
   - State cosine similarity: cos(z_k, z_{k-1})
   - Update alignment: cos(Δz_k, Δz_{k-1})

2. Prediction Features:
   - Top-1 confidence: max_v p_k(v)
   - Top-1 vs Top-2 probability margin: p_k^(1) - p_k^(2)
   - Logit entropy: H(p_k) = -Σ p_k log p_k
   - KL divergence: D_KL(p_k || p_{k-1})
   - Argmax flip indicator: 1[argmax(p_k) != argmax(p_{k-1})]

3. Spectral Features (from SVD of update matrix U_k):
   - Normalized variance shares: p_i = σ_i^2 / Σ σ_j^2
   - Spectral Entropy: H_spec = -Σ p_i log p_i
   - Effective Rank: exp(H_spec)
   - Top-1 Energy Ratio: p_1 = σ_1^2 / Σ σ_j^2
   Computed for BOTH:
     (a) Temporal depth window: U_k^(temp) = [Δz_{k-w+1}, ..., Δz_k]  (shape: w_eff x D)
     (b) Token window at depth k: U_k^(tok) = Δz_k over last m=16 tokens (shape: m_eff x D)

All computations cast inputs to FP32 for numerical stability even when Ouro runs in BF16.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

NAN = float("nan")

# Canonical column groupings for downstream Phase 2 modeling & ablations
GEOMETRIC_FEATURES: List[str] = [
    "geo_update_norm",
    "geo_rel_update_norm",
    "geo_state_cosine",
    "geo_update_alignment",
    "geo_update_norm_last",
    "geo_rel_update_norm_last",
    "geo_state_cosine_last",
    "geo_update_alignment_last",
]

PREDICTION_FEATURES: List[str] = [
    "pred_top1_conf",
    "pred_margin",
    "pred_entropy",
    "pred_kl_div",
    "pred_argmax_flip",
    "pred_top1_conf_last",
    "pred_margin_last",
    "pred_entropy_last",
    "pred_kl_div_last",
    "pred_argmax_flip_last",
]

SPECTRAL_TEMPORAL_FEATURES: List[str] = [
    "spec_temp_entropy",
    "spec_temp_eff_rank",
    "spec_temp_top1_energy",
    "spec_temp_last_entropy",
    "spec_temp_last_eff_rank",
    "spec_temp_last_top1_energy",
    "spec_temp_window_len",
]

SPECTRAL_TOKEN_FEATURES: List[str] = [
    "spec_tok_entropy",
    "spec_tok_eff_rank",
    "spec_tok_top1_energy",
    "spec_tok_window_len",
]

ALL_FEATURE_COLUMNS: List[str] = (
    GEOMETRIC_FEATURES
    + PREDICTION_FEATURES
    + SPECTRAL_TEMPORAL_FEATURES
    + SPECTRAL_TOKEN_FEATURES
)


def compute_svd_spectral_stats(
    update_matrix: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[float, float, float]:
    """Compute (spectral_entropy, effective_rank, top1_energy_ratio) from a 2D update matrix.

    Args:
        update_matrix: Tensor of shape (R, D) containing update vectors (R >= 1).
        eps: Numerical guard for near-zero matrices / log stability.

    Returns:
        (spectral_entropy, effective_rank, top1_energy_ratio)
        - Uses natural logarithm so effective_rank = exp(H_spec) in [1, min(R, D)].
        - For rank-1 or single-row (R=1) matrices, returns (0.0, 1.0, 1.0).
        - For degenerate zero matrices (total energy <= eps), returns (0.0, 1.0, 1.0).
    """
    if update_matrix.ndim != 2:
        raise ValueError(
            f"update_matrix must be 2D (R, D), got shape {tuple(update_matrix.shape)}"
        )
    if update_matrix.shape[0] == 0 or update_matrix.shape[1] == 0:
        return NAN, NAN, NAN

    mat = update_matrix.detach().to(dtype=torch.float32)
    # torch.linalg.svdvals returns singular values in descending order
    sigma = torch.linalg.svdvals(mat)
    energy = sigma.pow(2)
    total_energy = float(energy.sum().item())

    if not math.isfinite(total_energy) or total_energy <= eps:
        return 0.0, 1.0, 1.0

    p = energy / total_energy
    top1_energy = float(p[0].item())

    # Clamp strictly positive entries for entropy computation
    p_pos = p[p > eps]
    spectral_entropy = float(-(p_pos * torch.log(p_pos)).sum().item())
    # Numerical guard against tiny negative zero (e.g., -1e-9)
    spectral_entropy = max(0.0, spectral_entropy)
    effective_rank = math.exp(spectral_entropy)

    return spectral_entropy, effective_rank, top1_energy


def compute_geometric_features(
    states_up_to_k: torch.Tensor,
    depth_k: int,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Compute Geometric features at depth k using ONLY states z_0..z_k.

    Args:
        states_up_to_k: Tensor of shape (num_states, M, D) containing [z_0, z_1, ..., z_k]
            (must have num_states == depth_k + 1; extra states are rejected to prevent leakage).
        depth_k: Current recurrent depth k >= 1.
        eps: Numerical stability epsilon.
    """
    if depth_k < 1:
        raise ValueError(f"depth_k must be >= 1, got {depth_k}")
    if states_up_to_k.ndim != 3:
        raise ValueError(
            f"states_up_to_k must have shape (k+1, M, D), got {tuple(states_up_to_k.shape)}"
        )
    if states_up_to_k.shape[0] != depth_k + 1:
        raise ValueError(
            f"Strict no-leakage check failed: expected exactly k+1={depth_k + 1} states "
            f"(z_0..z_{depth_k}), got {states_up_to_k.shape[0]}"
        )

    z = states_up_to_k.detach().to(dtype=torch.float32)
    z_k = z[depth_k]          # (M, D)
    z_prev = z[depth_k - 1]   # (M, D)
    delta_k = z_k - z_prev    # (M, D)

    norm_delta_k = torch.linalg.vector_norm(delta_k, ord=2, dim=-1)    # (M,)
    norm_z_prev = torch.linalg.vector_norm(z_prev, ord=2, dim=-1)      # (M,)
    rel_norm = norm_delta_k / (norm_z_prev + eps)                      # (M,)
    state_cos = F.cosine_similarity(z_k, z_prev, dim=-1, eps=eps)      # (M,)

    if depth_k >= 2:
        delta_prev = z[depth_k - 1] - z[depth_k - 2]                   # (M, D)
        update_align = F.cosine_similarity(delta_k, delta_prev, dim=-1, eps=eps)
        align_mean = float(update_align.mean().item())
        align_last = float(update_align[-1].item())
    else:
        # Δz_0 does not exist at k=1
        align_mean = NAN
        align_last = NAN

    return {
        "geo_update_norm": float(norm_delta_k.mean().item()),
        "geo_rel_update_norm": float(rel_norm.mean().item()),
        "geo_state_cosine": float(state_cos.mean().item()),
        "geo_update_alignment": align_mean,
        "geo_update_norm_last": float(norm_delta_k[-1].item()),
        "geo_rel_update_norm_last": float(rel_norm[-1].item()),
        "geo_state_cosine_last": float(state_cos[-1].item()),
        "geo_update_alignment_last": align_last,
    }


def compute_prediction_features(
    logits_k: torch.Tensor,
    logits_prev: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute Prediction features at depth k from per-step logits p_k (and p_{k-1}).

    Args:
        logits_k: Tensor of shape (M, V) — logits from lm_head(z_k) over M span tokens.
        logits_prev: Optional tensor of shape (M, V) — logits from lm_head(z_{k-1}).
            Must be None when k == 1 (p_0 does not exist).
        eps: Numerical guard.
    """
    if logits_k.ndim != 2:
        raise ValueError(f"logits_k must have shape (M, V), got {tuple(logits_k.shape)}")
    if logits_prev is not None and logits_prev.shape != logits_k.shape:
        raise ValueError(
            f"logits_prev shape {tuple(logits_prev.shape)} != logits_k shape {tuple(logits_k.shape)}"
        )

    lk = logits_k.detach().to(dtype=torch.float32)
    log_pk = F.log_softmax(lk, dim=-1)
    pk = torch.exp(log_pk)

    # Top-1 confidence & Top-1 vs Top-2 margin
    top2_probs, _ = torch.topk(pk, k=min(2, pk.shape[-1]), dim=-1)
    top1_conf = top2_probs[:, 0]
    if top2_probs.shape[-1] >= 2:
        margin = top2_probs[:, 0] - top2_probs[:, 1]
    else:
        margin = top1_conf

    # Logit entropy H(p_k) = -Σ p_k * log(p_k) in nats
    # Safe against 0 * (-inf) via torch.where
    neg_p_log_p = torch.where(pk > eps, -pk * log_pk, torch.zeros_like(pk))
    entropy = neg_p_log_p.sum(dim=-1).clamp_min(0.0)

    if logits_prev is not None:
        lprev = logits_prev.detach().to(dtype=torch.float32)
        log_pprev = F.log_softmax(lprev, dim=-1)
        # D_KL(p_k || p_{k-1}) = Σ p_k * (log p_k - log p_{k-1})
        kl_terms = torch.where(
            pk > eps,
            pk * (log_pk - log_pprev),
            torch.zeros_like(pk),
        )
        kl_div = kl_terms.sum(dim=-1).clamp_min(0.0)
        argmax_k = torch.argmax(lk, dim=-1)
        argmax_prev = torch.argmax(lprev, dim=-1)
        flips = (argmax_k != argmax_prev).to(dtype=torch.float32)

        kl_mean = float(kl_div.mean().item())
        kl_last = float(kl_div[-1].item())
        flip_mean = float(flips.mean().item())
        flip_last = float(flips[-1].item())
    else:
        kl_mean = NAN
        kl_last = NAN
        flip_mean = NAN
        flip_last = NAN

    return {
        "pred_top1_conf": float(top1_conf.mean().item()),
        "pred_margin": float(margin.mean().item()),
        "pred_entropy": float(entropy.mean().item()),
        "pred_kl_div": kl_mean,
        "pred_argmax_flip": flip_mean,
        "pred_top1_conf_last": float(top1_conf[-1].item()),
        "pred_margin_last": float(margin[-1].item()),
        "pred_entropy_last": float(entropy[-1].item()),
        "pred_kl_div_last": kl_last,
        "pred_argmax_flip_last": flip_last,
    }


def compute_spectral_features(
    states_up_to_k: torch.Tensor,
    depth_k: int,
    temporal_window_w: int = 4,
    token_window_m: int = 16,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Compute Spectral features at depth k using BOTH temporal and token update matrices.

    Args:
        states_up_to_k: Tensor of shape (k+1, M, D) containing [z_0, ..., z_k] over M tokens.
        depth_k: Current recurrent depth k >= 1.
        temporal_window_w: Max depth steps w in temporal window [Δz_{k-w+1}, ..., Δz_k].
        token_window_m: Max trailing tokens m for token-window matrix U_k^(tok) of Δz_k.
        eps: Numerical guard.
    """
    if depth_k < 1:
        raise ValueError(f"depth_k must be >= 1, got {depth_k}")
    if states_up_to_k.ndim != 3:
        raise ValueError(
            f"states_up_to_k must have shape (k+1, M, D), got {tuple(states_up_to_k.shape)}"
        )
    if states_up_to_k.shape[0] != depth_k + 1:
        raise ValueError(
            f"Strict no-leakage check failed: expected exactly k+1={depth_k + 1} states, "
            f"got {states_up_to_k.shape[0]}"
        )

    z = states_up_to_k.detach().to(dtype=torch.float32)  # (k+1, M, D)
    # All updates Δz_1 .. Δz_k -> shape (k, M, D)
    deltas = z[1:] - z[:-1]

    # (a) Temporal depth window: [Δz_{k-w_eff+1}, ..., Δz_k]
    w_eff = min(temporal_window_w, depth_k)
    temp_deltas = deltas[depth_k - w_eff : depth_k]  # (w_eff, M, D)

    # Mean-pooled across the M span tokens -> (w_eff, D)
    u_temp_mean = temp_deltas.mean(dim=1)
    t_ent, t_erank, t_top1 = compute_svd_spectral_stats(u_temp_mean, eps=eps)

    # Last-token temporal matrix -> (w_eff, D)
    u_temp_last = temp_deltas[:, -1, :]
    tl_ent, tl_erank, tl_top1 = compute_svd_spectral_stats(u_temp_last, eps=eps)

    # (b) Token window of Δz_k over the last m tokens -> (m_eff, D)
    delta_k = deltas[depth_k - 1]  # (M, D)
    m_eff = min(token_window_m, delta_k.shape[0])
    u_tok = delta_k[-m_eff:, :]    # (m_eff, D)
    tok_ent, tok_erank, tok_top1 = compute_svd_spectral_stats(u_tok, eps=eps)

    return {
        "spec_temp_entropy": t_ent,
        "spec_temp_eff_rank": t_erank,
        "spec_temp_top1_energy": t_top1,
        "spec_temp_last_entropy": tl_ent,
        "spec_temp_last_eff_rank": tl_erank,
        "spec_temp_last_top1_energy": tl_top1,
        "spec_temp_window_len": float(w_eff),
        "spec_tok_entropy": tok_ent,
        "spec_tok_eff_rank": tok_erank,
        "spec_tok_top1_energy": tok_top1,
        "spec_tok_window_len": float(m_eff),
    }


def extract_all_features(
    states_up_to_k: torch.Tensor,
    logits_k: torch.Tensor,
    logits_prev: Optional[torch.Tensor],
    depth_k: int,
    temporal_window_w: int = 4,
    token_window_m: int = 16,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Compute all three diagnostic feature groups at depth k (strictly no k+1 leakage).

    Args:
        states_up_to_k: Tensor of shape (k+1, M, D) for [z_0, z_1, ..., z_k].
        logits_k: Tensor of shape (M, V) for step k.
        logits_prev: Optional tensor of shape (M, V) for step k-1 (None when k == 1).
        depth_k: Recurrent depth k >= 1.
        temporal_window_w: Depth window w for temporal spectral features.
        token_window_m: Token window m for spatial/token spectral features.
        eps: Numerical epsilon for geometric normalization.

    Returns:
        Flat dict mapping feature names to Python floats.
    """
    if depth_k == 1 and logits_prev is not None:
        raise ValueError("logits_prev must be None when depth_k == 1.")
    if depth_k >= 2 and logits_prev is None:
        raise ValueError(f"logits_prev is required when depth_k == {depth_k} >= 2.")

    feats: Dict[str, float] = {}
    feats.update(compute_geometric_features(states_up_to_k, depth_k=depth_k, eps=eps))
    feats.update(compute_prediction_features(logits_k, logits_prev=logits_prev))
    feats.update(
        compute_spectral_features(
            states_up_to_k,
            depth_k=depth_k,
            temporal_window_w=temporal_window_w,
            token_window_m=token_window_m,
        )
    )
    return feats
