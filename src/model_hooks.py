"""Defensive model loading, recurrent depth control, and state/logit hooks for Ouro-1.4B.

Design principles:
1. Never blindly hardcode private layer paths; discover modules dynamically via
   `discover_ouro_components(model)` with clear error messages if missing.
2. Disable adaptive early exit (`early_exit_threshold = 1.0`) when evaluating fixed
   recurrent depths k = 1..8 so every token executes all k loops.
3. Capture z_0 via an input-embedding forward hook and z_1..z_k via Ouro's native
   `hidden_states_list` (priority 1) or a final-norm forward hook (priority 2),
   verifying `len(step_states) == depth_k`.
4. Slice hidden states to the compact target span (M <= 16 tokens) BEFORE projecting
   through `lm_head` to avoid allocating full-sequence [B, L, V] logit tensors.
"""

from __future__ import annotations

import logging
import sys
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class OuroArchitectureInfo:
    """Discovered module references and depth-control handles for an Ouro model."""

    model_class: str
    backbone_name: str
    backbone: nn.Module
    embed_module: nn.Module
    norm_module: nn.Module
    lm_head: nn.Module
    early_exit_gate: Optional[nn.Module] = None
    depth_attr_targets: List[Tuple[str, Any, str]] = field(default_factory=list)
    threshold_attr_targets: List[Tuple[str, Any, str]] = field(default_factory=list)


@dataclass
class ExtractedItemStates:
    """Per-example extracted states and logits strictly up to depth k (no k+1 leakage)."""

    depth_k: int
    # Tensor of shape (k + 1, M, D) containing [z_0, z_1, ..., z_k]
    states_up_to_k: torch.Tensor
    # Tensor of shape (M, V) for step k
    logits_k: torch.Tensor
    # Tensor of shape (M, V) for step k-1, or None when k == 1
    logits_prev: Optional[torch.Tensor]
    # Optional full list [p_1_logits, ..., p_k_logits], each (M, V), if requested
    all_step_logits: Optional[List[torch.Tensor]] = None
    # Optional scalar mean early-exit gate logit at step k (auxiliary metadata)
    gate_logit_k: Optional[float] = None
    # Which extraction source produced z_1..z_k ("native_output" or "norm_hook")
    state_source: str = "unknown"


def check_transformers_version(strict: bool = False) -> str:
    """Verify transformers version compatibility (<4.56.0 required for Ouro)."""
    import transformers

    version_str = transformers.__version__
    parts = []
    for tok in version_str.split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    major, minor = (parts + [0, 0])[:2]

    if (major, minor) >= (4, 56):
        msg = (
            f"Detected transformers=={version_str}, but ByteDance/Ouro-1.4B requires "
            "transformers < 4.56.0 (recommended: transformers==4.54.1) due to "
            "UniversalTransformerCache API changes."
        )
        if strict:
            raise RuntimeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return version_str


def _resolve_dtype(dtype_name: str, device_is_cuda: bool) -> torch.dtype:
    name = dtype_name.lower().strip()
    if not device_is_cuda:
        if name in {"auto", "bfloat16", "bf16", "float16", "fp16"}:
            if name != "auto":
                logger.warning("CUDA not available; falling back from %s to float32.", dtype_name)
            return torch.float32
        if name in {"float32", "fp32"}:
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype_name!r}")

    bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    if name == "auto":
        chosen = torch.bfloat16 if bf16_ok else torch.float16
        logger.info("Auto-selected dtype=%s (native bf16 supported=%s).", chosen, bf16_ok)
        return chosen
    if name in {"bfloat16", "bf16"} and not bf16_ok:
        logger.warning(
            "GPU does not natively support bfloat16 (e.g., Turing T4); "
            "falling back to float16 for Tensor Core speed and kernel compatibility."
        )
        return torch.float16

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name!r}")
    return mapping[name]


def patch_ouro_universal_cache(model: nn.Module) -> bool:
    """Patch Ouro's UniversalTransformerCache for transformers==4.54.x compatibility.

    In transformers 4.54+, `DynamicCache.key_cache` and `value_cache` became read-only
    `@property` descriptors without setters, causing `UniversalTransformerCache.__init__`
    (`self.key_cache = []`) to raise `AttributeError: property 'key_cache' has no setter`.
    In addition, older revisions of `UniversalTransformerCache` omit `get_mask_sizes()`,
    which causes `create_causal_mask()` to miscompute KV mask lengths during batched
    generation when `self.layers` is empty.

    Returns True if a patch was applied.
    """
    mod = sys.modules.get(type(model).__module__)
    if mod is None:
        return False

    cache_cls = getattr(mod, "UniversalTransformerCache", None)
    if cache_cls is None:
        return False

    patched = False

    # 1. Fix read-only key_cache / value_cache inherited from DynamicCache (transformers 4.54+)
    for attr, backing in (("key_cache", "_ut_key_cache"), ("value_cache", "_ut_value_cache")):
        descriptor = getattr(cache_cls, attr, None)
        if isinstance(descriptor, property) and descriptor.fset is None:
            def _make_prop(backing_name: str):
                def _getter(self):
                    if not hasattr(self, backing_name):
                        setattr(self, backing_name, [])
                    return getattr(self, backing_name)

                def _setter(self, value):
                    setattr(self, backing_name, value)

                return property(_getter, _setter)

            setattr(cache_cls, attr, _make_prop(backing))
            patched = True

    # 2. Ensure get_mask_sizes() uses UniversalTransformerCache.get_seq_length()
    if "get_mask_sizes" not in cache_cls.__dict__:
        def _ut_get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int = 0):
            # In UniversalTransformerCache, key_cache[layer_idx] may be None on prefill
            # or unpopulated for current_ut > 0 on the first pass; get_seq_length() returns
            # the cached sequence length cleanly across layers.
            cached_len = int(self.get_seq_length())
            query_len = int(cache_position.shape[0])
            return cached_len + query_len, 0

        cache_cls.get_mask_sizes = _ut_get_mask_sizes
        patched = True

    if patched:
        logger.info(
            "Applied runtime compatibility patch to %s.UniversalTransformerCache "
            "(key_cache/value_cache setters + get_mask_sizes).",
            mod.__name__,
        )
    return patched


def load_ouro_model(
    model_name: str = "ByteDance/Ouro-1.4B",
    dtype: str = "bfloat16",
    device_map: str = "auto",
    max_ut_steps: int = 8,
    disable_early_exit: bool = True,
    trust_remote_code: bool = True,
) -> Tuple[nn.Module, Any, OuroArchitectureInfo]:
    """Load Ouro model & tokenizer defensively and return discovered architecture handles."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    check_transformers_version(strict=False)
    torch_dtype = _resolve_dtype(dtype, device_is_cuda=torch.cuda.is_available())

    config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if hasattr(config, "total_ut_steps"):
        config.total_ut_steps = max_ut_steps
    if disable_early_exit and hasattr(config, "early_exit_threshold"):
        config.early_exit_threshold = 1.0

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    load_kwargs: Dict[str, Any] = {
        "config": config,
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
    }
    if torch.cuda.is_available():
        load_kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.eval()
    patch_ouro_universal_cache(model)

    arch_info = discover_ouro_components(model)
    set_recurrent_depth(
        model,
        k=max_ut_steps,
        disable_early_exit=disable_early_exit,
        arch_info=arch_info,
    )
    return model, tokenizer, arch_info


def discover_ouro_components(model: nn.Module) -> OuroArchitectureInfo:
    """Dynamically inspect an Ouro (or compatible) CausalLM and locate key modules."""
    # 1. Locate backbone
    backbone = None
    backbone_name = ""
    for candidate in ("model", "transformer", "base_model"):
        mod = getattr(model, candidate, None)
        if isinstance(mod, nn.Module) and mod is not model:
            backbone = mod
            backbone_name = candidate
            break
    if backbone is None:
        backbone = model
        backbone_name = "<root>"

    # 2. Locate input embedding module
    embed_module = None
    if hasattr(model, "get_input_embeddings") and callable(model.get_input_embeddings):
        embed_module = model.get_input_embeddings()
    if embed_module is None:
        for candidate in ("embed_tokens", "wte", "embeddings"):
            mod = getattr(backbone, candidate, None)
            if isinstance(mod, nn.Module):
                embed_module = mod
                break
    if embed_module is None:
        raise RuntimeError(
            f"Could not locate input embedding module on {type(model).__name__}. "
            f"Backbone children: {[n for n, _ in backbone.named_children()]}"
        )

    # 3. Locate final normalization module (called at the end of each recurrent loop)
    norm_module = None
    for candidate in ("norm", "final_layernorm", "ln_f", "final_norm"):
        mod = getattr(backbone, candidate, None)
        if isinstance(mod, nn.Module):
            norm_module = mod
            break
    if norm_module is None:
        raise RuntimeError(
            f"Could not locate final norm module on backbone '{backbone_name}' "
            f"({type(backbone).__name__}). Available children: "
            f"{[n for n, _ in backbone.named_children()]}"
        )

    # 4. Locate output projection (lm_head)
    lm_head = None
    if hasattr(model, "get_output_embeddings") and callable(model.get_output_embeddings):
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        for candidate in ("lm_head", "embed_out", "output_projection"):
            mod = getattr(model, candidate, None)
            if isinstance(mod, nn.Module):
                lm_head = mod
                break
    if lm_head is None:
        raise RuntimeError(
            f"Could not locate output lm_head on {type(model).__name__}. "
            f"Top-level children: {[n for n, _ in model.named_children()]}"
        )

    # 5. Locate optional early-exit gate
    early_exit_gate = None
    for owner in (backbone, model):
        for candidate in ("early_exit_gate", "exit_gate", "halting_gate"):
            mod = getattr(owner, candidate, None)
            if isinstance(mod, nn.Module):
                early_exit_gate = mod
                break
        if early_exit_gate is not None:
            break

    # 6. Locate all objects holding recurrent depth / early-exit threshold attributes
    depth_attr_names = ("total_ut_steps", "num_recurrent_steps", "num_loops")
    threshold_attr_names = ("early_exit_threshold", "exit_threshold")

    depth_targets: List[Tuple[str, Any, str]] = []
    threshold_targets: List[Tuple[str, Any, str]] = []
    seen_ids = set()

    def _scan_object(label: str, obj: Any) -> None:
        if obj is None or id(obj) in seen_ids:
            return
        seen_ids.add(id(obj))
        for attr in depth_attr_names:
            if hasattr(obj, attr) and isinstance(getattr(obj, attr), int):
                depth_targets.append((label, obj, attr))
        for attr in threshold_attr_names:
            val = getattr(obj, attr, None)
            if isinstance(val, (int, float)):
                threshold_targets.append((label, obj, attr))

    _scan_object("model.config", getattr(model, "config", None))
    _scan_object("backbone.config", getattr(backbone, "config", None))
    _scan_object("model", model)
    _scan_object(f"model.{backbone_name}", backbone)
    for name, mod in model.named_modules():
        _scan_object(name or "model", mod)

    return OuroArchitectureInfo(
        model_class=type(model).__name__,
        backbone_name=backbone_name,
        backbone=backbone,
        embed_module=embed_module,
        norm_module=norm_module,
        lm_head=lm_head,
        early_exit_gate=early_exit_gate,
        depth_attr_targets=depth_targets,
        threshold_attr_targets=threshold_targets,
    )


def set_recurrent_depth(
    model: nn.Module,
    k: int,
    disable_early_exit: bool = True,
    arch_info: Optional[OuroArchitectureInfo] = None,
) -> Optional[int]:
    """Dynamically set Ouro's recurrent depth k (and optionally disable early exit).

    Returns the previous depth if found.
    """
    if k < 1:
        raise ValueError(f"Recurrent depth k must be >= 1, got {k}")

    info = arch_info or discover_ouro_components(model)
    if not info.depth_attr_targets:
        raise RuntimeError(
            "No recurrent depth attribute (e.g. `total_ut_steps`) was found on "
            f"{info.model_class} or its config. Run `scripts/inspect_ouro.py` to inspect."
        )

    prev_depth: Optional[int] = None
    for _, obj, attr in info.depth_attr_targets:
        if prev_depth is None:
            prev_depth = int(getattr(obj, attr))
        setattr(obj, attr, int(k))

    if disable_early_exit:
        for _, obj, attr in info.threshold_attr_targets:
            setattr(obj, attr, 1.0)
        # Also set on config if attribute exists or is read via getattr(..., 1.0)
        cfg = getattr(model, "config", None)
        if cfg is not None and hasattr(cfg, "early_exit_threshold"):
            cfg.early_exit_threshold = 1.0

    return prev_depth


@contextmanager
def recurrent_depth(
    model: nn.Module,
    k: int,
    disable_early_exit: bool = True,
    arch_info: Optional[OuroArchitectureInfo] = None,
) -> Iterator[None]:
    """Context manager that temporarily sets Ouro's recurrent depth to k."""
    info = arch_info or discover_ouro_components(model)
    prev_k = set_recurrent_depth(
        model,
        k=k,
        disable_early_exit=disable_early_exit,
        arch_info=info,
    )
    try:
        yield
    finally:
        if prev_k is not None:
            set_recurrent_depth(
                model,
                k=prev_k,
                disable_early_exit=disable_early_exit,
                arch_info=info,
            )


def _compute_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute RoPE-safe position_ids for left- or right-padded batches."""
    pos = attention_mask.long().cumsum(dim=-1) - 1
    pos = pos.masked_fill(attention_mask == 0, 0)
    return pos


def _extract_native_step_states(backbone_output: Any) -> Optional[List[torch.Tensor]]:
    """Inspect backbone output defensively for Ouro's native per-step hidden states list.

    Supports both:
      - OuroModel's 3-tuple return: (BaseModelOutputWithPast, hidden_states_list, gate_list)
      - Dataclass / dict outputs with a `hidden_states_list` (or similar) attribute.
    """
    if isinstance(backbone_output, tuple) and len(backbone_output) >= 2:
        cand = backbone_output[1]
        if isinstance(cand, (list, tuple)) and len(cand) > 0 and torch.is_tensor(cand[0]):
            return list(cand)

    candidate_attrs = (
        "hidden_states_list",
        "ut_hidden_states",
        "loop_hidden_states",
        "all_ut_hidden_states",
    )
    for attr in candidate_attrs:
        val = getattr(backbone_output, attr, None)
        if isinstance(val, (list, tuple)) and len(val) > 0 and torch.is_tensor(val[0]):
            return list(val)
    return None


def _extract_native_gate_list(backbone_output: Any) -> Optional[List[torch.Tensor]]:
    """Inspect backbone output defensively for Ouro's early-exit gate logits."""
    if isinstance(backbone_output, tuple) and len(backbone_output) >= 3:
        cand = backbone_output[2]
        if isinstance(cand, (list, tuple)) and len(cand) > 0 and torch.is_tensor(cand[0]):
            return list(cand)

    for attr in ("gate_list", "early_exit_logits", "exit_gate_logits"):
        val = getattr(backbone_output, attr, None)
        if isinstance(val, (list, tuple)) and len(val) > 0 and torch.is_tensor(val[0]):
            return list(val)
    return None


def extract_step_states_and_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    depth_k: int,
    span_slices: Optional[Sequence[Tuple[int, int]]] = None,
    token_window_m: int = 16,
    return_all_logits: bool = False,
    disable_early_exit: bool = True,
    arch_info: Optional[OuroArchitectureInfo] = None,
) -> List[ExtractedItemStates]:
    """Run a single depth-k forward pass and extract z_0..z_k and per-step logits.

    Strict No-Leakage Guarantee:
      - Sets model depth to `depth_k` (never `depth_k + 1`).
      - Verifies that exactly `depth_k` recurrent updates were executed.
      - Slices hidden states to each example's compact span `(M_i <= token_window_m)`
        BEFORE applying `lm_head` to stay well inside 24 GB VRAM.

    Args:
        model: Loaded OuroForCausalLM (or compatible model).
        input_ids: Tensor of shape (B, L).
        attention_mask: Tensor of shape (B, L), 1 for real tokens, 0 for padding.
        depth_k: Exact recurrent depth k >= 1.
        span_slices: Optional list of (start_idx, end_idx) per batch item specifying
            the token indices to extract. If None, automatically selects the last
            `min(token_window_m, valid_len)` content-predicting positions per item.
        token_window_m: Fallback window length when span_slices is None.
        return_all_logits: If True, also compute logits for all steps p_1..p_k.
            If False (default for fast inline extraction), only computes p_k and p_{k-1}.
        disable_early_exit: Force early_exit_threshold=1.0 so all k steps execute.
        arch_info: Optional pre-discovered OuroArchitectureInfo.

    Returns:
        List of ExtractedItemStates of length B (on CPU or model device; sliced compactly).
    """
    info = arch_info or discover_ouro_components(model)
    set_recurrent_depth(
        model,
        k=depth_k,
        disable_early_exit=disable_early_exit,
        arch_info=info,
    )

    batch_size, seq_len = input_ids.shape
    if span_slices is None:
        computed_slices: List[Tuple[int, int]] = []
        for b in range(batch_size):
            valid_idx = torch.nonzero(attention_mask[b] > 0, as_tuple=False).squeeze(-1)
            if valid_idx.numel() == 0:
                computed_slices.append((max(0, seq_len - 1), seq_len))
                continue
            first_valid = int(valid_idx[0].item())
            last_valid = int(valid_idx[-1].item())
            # Prefer content-predicting positions [..., last_valid - 1] (excluding <eos> pred)
            # when sequence has at least 2 valid tokens.
            if last_valid > first_valid:
                end = last_valid  # exclusive -> includes up to last_valid - 1
            else:
                end = last_valid + 1
            start = max(first_valid, end - token_window_m)
            computed_slices.append((start, end))
        span_slices = computed_slices
    else:
        if len(span_slices) != batch_size:
            raise ValueError(
                f"span_slices length ({len(span_slices)}) != batch_size ({batch_size})"
            )

    captured_z0: List[torch.Tensor] = []
    captured_norm: List[torch.Tensor] = []
    captured_gate: List[torch.Tensor] = []

    def _embed_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        tensor = out[0] if isinstance(out, tuple) else out
        captured_z0.append(tensor.detach())

    def _norm_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        tensor = out[0] if isinstance(out, tuple) else out
        captured_norm.append(tensor.detach())

    def _gate_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        tensor = out[0] if isinstance(out, tuple) else out
        captured_gate.append(tensor.detach())

    handles = [
        info.embed_module.register_forward_hook(_embed_hook),
        info.norm_module.register_forward_hook(_norm_hook),
    ]
    if info.early_exit_gate is not None:
        handles.append(info.early_exit_gate.register_forward_hook(_gate_hook))

    try:
        position_ids = _compute_position_ids(attention_mask)
        with torch.inference_mode():
            backbone_out = info.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            )
    finally:
        for h in handles:
            h.remove()

    # Validate z_0 capture
    if not captured_z0:
        raise RuntimeError(
            "Embedding forward hook did not fire; could not capture z_0."
        )
    z0_full = captured_z0[0]  # (B, L, D)

    # Resolve z_1 .. z_k: Priority 1 = native output list, Priority 2 = norm hook
    native_states = _extract_native_step_states(backbone_out)
    if native_states is not None and len(native_states) == depth_k:
        step_states_full = [t.detach() for t in native_states]
        state_source = "native_output"
    elif len(captured_norm) == depth_k:
        step_states_full = captured_norm
        state_source = "norm_hook"
    else:
        native_len = len(native_states) if native_states is not None else None
        raise RuntimeError(
            f"Expected exactly depth_k={depth_k} per-step hidden states, but got "
            f"native_output={native_len} and norm_hook={len(captured_norm)}. "
            "Run `scripts/inspect_ouro.py` to verify Ouro's recurrent loop behavior."
        )

    # Optional gate logits
    native_gates = _extract_native_gate_list(backbone_out)
    gate_tensors = (
        [g.detach() for g in native_gates]
        if (native_gates is not None and len(native_gates) == depth_k)
        else (captured_gate if len(captured_gate) == depth_k else None)
    )

    # Slice compact spans and project ONLY needed span states through lm_head
    results: List[ExtractedItemStates] = []
    with torch.inference_mode():
        for b in range(batch_size):
            start, end = span_slices[b]
            if end <= start:
                raise ValueError(f"Invalid empty span slice {(start, end)} for batch item {b}")

            # Stack [z_0, z_1, ..., z_k] on span -> shape (k+1, M, D)
            per_step_spans = [z0_full[b, start:end, :]]
            for s_idx in range(depth_k):
                per_step_spans.append(step_states_full[s_idx][b, start:end, :])
            states_k = torch.stack(per_step_spans, dim=0)  # (k+1, M, D)

            # Project through lm_head (keep model dtype for projection, features cast to FP32)
            if return_all_logits:
                all_logits = [
                    info.lm_head(states_k[j]) for j in range(1, depth_k + 1)
                ]
                logits_k = all_logits[-1]
                logits_prev = all_logits[-2] if depth_k >= 2 else None
            else:
                all_logits = None
                logits_k = info.lm_head(states_k[depth_k])
                logits_prev = info.lm_head(states_k[depth_k - 1]) if depth_k >= 2 else None

            gate_val: Optional[float] = None
            if gate_tensors is not None:
                g_span = gate_tensors[depth_k - 1][b, start:end]
                gate_val = float(g_span.float().mean().item())

            results.append(
                ExtractedItemStates(
                    depth_k=depth_k,
                    states_up_to_k=states_k,
                    logits_k=logits_k,
                    logits_prev=logits_prev,
                    all_step_logits=all_logits,
                    gate_logit_k=gate_val,
                    state_source=state_source,
                )
            )

    # Release full-sequence tensors promptly
    del z0_full, step_states_full, captured_z0, captured_norm, captured_gate, backbone_out
    return results
