"""Phase 2: Controlled Harmful-Transition Prediction, Ablations, Calibration & OOD Transfer.

Directly executes Objectives 3 & 4 of the ATML Project Proposal with strict zero-leakage guarantees:
1. Filters to currently-correct transitions (`y_k == 1`), predicting harmful updates
   (`y_{k+1} == 0`, `is_harmful == 1`) vs safe updates (`y_{k+1} == 1`, `is_harmful == 0`).
2. Evaluates TWO regimes side-by-side:
   - `k_ge_2` (Primary): all k >= 2 transitions where lag-1 features are defined (0 NaNs).
   - `k_ge_4` (Unconfounded Constant-Window Check): k >= 4 where temporal window w = 4 is
     identical for every row (eliminates window-length confounds + isolates depth extrapolation).
3. Strictly groups all cross-validation folds by `question_id` (`StratifiedGroupKFold`),
   asserting disjoint question sets across every fold and fitting scalers strictly inside folds.
4. Excludes `spec_temp_window_len` and `spec_tok_window_len` from spectral feature groups so
   spectral predictors cannot implicitly leak depth `k` through window size.
5. Evaluates AUROC, AUPRC, Precision, Recall, F1 (threshold chosen strictly on training folds),
   Brier Score, Expected Calibration Error (ECE), and paired question-level cluster bootstrap
   95% CIs & p-values for incremental gain (ΔAUROC / ΔAUPRC).
6. Evaluates zero-shot OOD transfer (GSM8K-500 -> MATH-500 and reverse MATH-500 -> GSM8K-500),
   plus within-MATH-500 grouped CV.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import GEOMETRIC_FEATURES, PREDICTION_FEATURES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Controlled Feature Groups (window-length metadata excluded to avoid k-leakage)
# ---------------------------------------------------------------------------

SPECTRAL_TEMP_CORE: List[str] = [
    "spec_temp_entropy",
    "spec_temp_eff_rank",
    "spec_temp_top1_energy",
    "spec_temp_last_entropy",
    "spec_temp_last_eff_rank",
    "spec_temp_last_top1_energy",
]

SPECTRAL_TOK_CORE: List[str] = [
    "spec_tok_entropy",
    "spec_tok_eff_rank",
    "spec_tok_top1_energy",
]

SPECTRAL_CORE: List[str] = SPECTRAL_TEMP_CORE + SPECTRAL_TOK_CORE


def get_feature_sets() -> Dict[str, List[str]]:
    """Return ordered ablation ladder testing incremental value of Spectral features."""
    return {
        "depth_only": ["k"],
        "geo_only": list(GEOMETRIC_FEATURES),
        "pred_only": list(PREDICTION_FEATURES),
        "spec_temp_only": list(SPECTRAL_TEMP_CORE),
        "spec_tok_only": list(SPECTRAL_TOK_CORE),
        "spec_all_only": list(SPECTRAL_CORE),
        "k_plus_ouro_gate": ["k", "ouro_gate_logit_k"],
        "k_plus_geo": ["k"] + list(GEOMETRIC_FEATURES),
        "k_plus_pred": ["k"] + list(PREDICTION_FEATURES),
        "k_plus_geo_pred": ["k"] + list(GEOMETRIC_FEATURES) + list(PREDICTION_FEATURES),
        "k_plus_spec_temp": ["k"] + list(SPECTRAL_TEMP_CORE),
        "k_plus_spec_tok": ["k"] + list(SPECTRAL_TOK_CORE),
        "k_plus_spec": ["k"] + list(SPECTRAL_CORE),
        "k_plus_geo_pred_spec": (
            ["k"]
            + list(GEOMETRIC_FEATURES)
            + list(PREDICTION_FEATURES)
            + list(SPECTRAL_CORE)
        ),
    }


def make_model(model_name: str, seed: int = 42) -> Pipeline:
    """Build a lightweight, regularized scikit-learn Pipeline (all preprocessing inside fold)."""
    name = model_name.lower().strip()
    if name == "logreg_l2":
        clf = LogisticRegression(
            C=0.1,
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
    if name == "logreg_c1":
        clf = LogisticRegression(
            C=1.0,
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
    if name == "gbdt":
        # Fast, well-regularized shallow GBDT (ideal for ~150-300 positives, no OpenMP thrash)
        clf = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=20,
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", clf),
        ])
    if name == "hgb":
        # Shallow regularized gradient boosting to prevent overfitting on ~150-200 positives
        clf = HistGradientBoostingClassifier(
            max_depth=3,
            learning_rate=0.05,
            max_iter=100,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", clf),
        ])
    if name == "rf":
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=5,
            min_samples_leaf=15,
            random_state=seed,
            n_jobs=-1,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", clf),
        ])
    if name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(32,),
            alpha=1.0,
            max_iter=400,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
    raise ValueError(f"Unknown model_name: {model_name!r}")


# ---------------------------------------------------------------------------
# Metrics, Calibration (ECE & Brier), and Question-Clustered Paired Bootstrap
# ---------------------------------------------------------------------------

def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width bins on [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y_true) == 0:
        return float("nan")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(y_prob[mask].mean())
            avg_acc = float(y_true[mask].mean())
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def select_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select F1-maximizing probability threshold strictly on training data."""
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    if len(thresh) == 0:
        return 0.5
    f1s = 2.0 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    best_idx = int(np.argmax(f1s))
    return float(thresh[best_idx])


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    top_frac: float = 0.15,
) -> Dict[str, float]:
    """Compute full Proposal Section III evaluation metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)

    has_both = len(np.unique(y_true)) == 2
    auroc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")
    auprc = float(average_precision_score(y_true, y_prob)) if has_both else float("nan")
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=10)

    y_pred = (y_prob >= threshold).astype(int)
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # Fixed alert-rate operating point (top `top_frac` highest-risk predictions)
    k_top = max(1, int(round(top_frac * len(y_prob))))
    top_idx = np.argsort(-y_prob)[:k_top]
    top_pred = np.zeros_like(y_true)
    top_pred[top_idx] = 1
    prec_at_top = float(precision_score(y_true, top_pred, zero_division=0))
    rec_at_top = float(recall_score(y_true, top_pred, zero_division=0))

    return {
        "n_rows": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "pos_rate": float(y_true.mean()),
        "auroc": auroc,
        "auprc": auprc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "prec_at_top15": prec_at_top,
        "rec_at_top15": rec_at_top,
        "brier": brier,
        "ece": ece,
        "threshold": float(threshold),
    }


def _fast_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U AUROC (matches sklearn.metrics.roc_auc_score to 1e-12)."""
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def _fast_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast step-function Average Precision (matches sklearn average_precision_score)."""
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    # Group ties (matching sklearn's distinct-threshold precision-recall step integral)
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    fps = (1 + threshold_idx) - tps
    precisions = tps / (tps + fps)
    recalls = tps / n_pos
    prev_recalls = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - prev_recalls) * precisions))


def _build_cluster_bootstrap_indices(
    y_true: np.ndarray,
    question_ids: np.ndarray,
    n_boot: int,
    seed: int = 42,
) -> List[np.ndarray]:
    """Precompute valid question-clustered bootstrap row index arrays once per split."""
    rng = np.random.default_rng(seed)
    unique_q = np.unique(question_ids)
    idx_lists = [np.where(question_ids == q)[0] for q in unique_q]
    n_q = len(idx_lists)

    valid_draws: List[np.ndarray] = []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_q, size=n_q)
        row_idx = np.concatenate([idx_lists[i] for i in sampled])
        n_pos = int(y_true[row_idx].sum())
        if 0 < n_pos < len(row_idx):
            valid_draws.append(row_idx)
    return valid_draws


def question_cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    question_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    boot_indices: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, float]:
    """Compute question-clustered bootstrap 95% CIs for AUROC and AUPRC."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    draws = (
        boot_indices
        if boot_indices is not None
        else _build_cluster_bootstrap_indices(y_true, np.asarray(question_ids), n_boot=n_boot, seed=seed)
    )

    if not draws:
        return {
            "auroc_ci_lo": float("nan"),
            "auroc_ci_hi": float("nan"),
            "auprc_ci_lo": float("nan"),
            "auprc_ci_hi": float("nan"),
        }

    aurocs = np.fromiter((_fast_auroc(y_true[idx], y_prob[idx]) for idx in draws), dtype=float, count=len(draws))
    auprcs = np.fromiter((_fast_auprc(y_true[idx], y_prob[idx]) for idx in draws), dtype=float, count=len(draws))

    return {
        "auroc_ci_lo": float(np.percentile(aurocs, 2.5)),
        "auroc_ci_hi": float(np.percentile(aurocs, 97.5)),
        "auprc_ci_lo": float(np.percentile(auprcs, 2.5)),
        "auprc_ci_hi": float(np.percentile(auprcs, 97.5)),
    }


def paired_question_bootstrap_test(
    y_true: np.ndarray,
    prob_full: np.ndarray,
    prob_base: np.ndarray,
    question_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    boot_indices: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, float]:
    """Paired question-cluster bootstrap test for ΔAUROC = AUROC(full) - AUROC(base).

    Resamples entire `question_id` clusters simultaneously for both models to account for
    within-question correlation across depths k.
    """
    y_true = np.asarray(y_true, dtype=int)
    prob_full = np.asarray(prob_full, dtype=float)
    prob_base = np.asarray(prob_base, dtype=float)

    obs_auroc_full = _fast_auroc(y_true, prob_full)
    obs_auroc_base = _fast_auroc(y_true, prob_base)
    obs_delta_auroc = obs_auroc_full - obs_auroc_base

    obs_auprc_full = _fast_auprc(y_true, prob_full)
    obs_auprc_base = _fast_auprc(y_true, prob_base)
    obs_delta_auprc = obs_auprc_full - obs_auprc_base

    draws = (
        boot_indices
        if boot_indices is not None
        else _build_cluster_bootstrap_indices(y_true, np.asarray(question_ids), n_boot=n_boot, seed=seed)
    )

    arr_a = np.fromiter(
        (_fast_auroc(y_true[idx], prob_full[idx]) - _fast_auroc(y_true[idx], prob_base[idx]) for idx in draws),
        dtype=float,
        count=len(draws),
    )
    arr_p = np.fromiter(
        (_fast_auprc(y_true[idx], prob_full[idx]) - _fast_auprc(y_true[idx], prob_base[idx]) for idx in draws),
        dtype=float,
        count=len(draws),
    )

    # One-sided p-value for H1: full > base, and two-sided bootstrap p-value
    p_one_sided_a = float((np.sum(arr_a <= 0.0) + 1) / (len(arr_a) + 1)) if len(arr_a) else float("nan")
    p_two_sided_a = (
        float(2.0 * min((np.sum(arr_a <= 0.0) + 1), (np.sum(arr_a >= 0.0) + 1)) / (len(arr_a) + 1))
        if len(arr_a)
        else float("nan")
    )
    p_two_sided_a = min(1.0, p_two_sided_a)

    p_one_sided_p = float((np.sum(arr_p <= 0.0) + 1) / (len(arr_p) + 1)) if len(arr_p) else float("nan")

    return {
        "auroc_base": obs_auroc_base,
        "auroc_full": obs_auroc_full,
        "delta_auroc": obs_delta_auroc,
        "delta_auroc_ci_lo": float(np.percentile(arr_a, 2.5)) if len(arr_a) else float("nan"),
        "delta_auroc_ci_hi": float(np.percentile(arr_a, 97.5)) if len(arr_a) else float("nan"),
        "p_one_sided_auroc": p_one_sided_a,
        "p_two_sided_auroc": p_two_sided_a,
        "auprc_base": obs_auprc_base,
        "auprc_full": obs_auprc_full,
        "delta_auprc": obs_delta_auprc,
        "delta_auprc_ci_lo": float(np.percentile(arr_p, 2.5)) if len(arr_p) else float("nan"),
        "delta_auprc_ci_hi": float(np.percentile(arr_p, 97.5)) if len(arr_p) else float("nan"),
        "p_one_sided_auprc": p_one_sided_p,
        "n_boot_valid": int(len(arr_a)),
    }


# ---------------------------------------------------------------------------
# Strict Grouped Cross-Validation & OOD Transfer
# ---------------------------------------------------------------------------

def filter_regime(df: pd.DataFrame, min_k: int = 2, only_correct_k: bool = True) -> pd.DataFrame:
    """Filter transitions dataframe to a clean evaluation regime."""
    sub = df[df["k"] >= min_k].copy()
    if only_correct_k:
        sub = sub[sub["y_k"] == 1].copy()
    return sub.reset_index(drop=True)


def run_grouped_cv(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str = "logreg_l2",
    n_splits: int = 5,
    seed: int = 42,
    n_boot: int = 2000,
    boot_indices: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Run strictly question-grouped CV (`StratifiedGroupKFold`) and return metrics + OOF probs."""
    X = df[list(feature_cols)].to_numpy(dtype=float)
    y = df["is_harmful"].to_numpy(dtype=int)
    groups = df["question_id"].to_numpy()

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_probs = np.zeros(len(df), dtype=float)
    oof_preds = np.zeros(len(df), dtype=int)
    fold_thresholds: List[float] = []
    fold_aurocs: List[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X, y, groups)):
        # Strict no-leakage assertion: zero question overlap between train and validation folds
        tr_q = set(groups[tr_idx])
        va_q = set(groups[va_idx])
        assert tr_q.isdisjoint(va_q), f"LEAKAGE DETECTED in fold {fold_idx}: overlapping question_ids!"

        pipe = make_model(model_name, seed=seed + fold_idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X[tr_idx], y[tr_idx])
            tr_probs = pipe.predict_proba(X[tr_idx])[:, 1]
            va_probs = pipe.predict_proba(X[va_idx])[:, 1]

        # Select operating threshold strictly on training fold
        thresh = select_f1_threshold(y[tr_idx], tr_probs)
        fold_thresholds.append(thresh)
        oof_probs[va_idx] = va_probs
        oof_preds[va_idx] = (va_probs >= thresh).astype(int)

        if len(np.unique(y[va_idx])) == 2:
            fold_aurocs.append(float(roc_auc_score(y[va_idx], va_probs)))

    median_thresh = float(np.median(fold_thresholds))
    metrics = compute_classification_metrics(y, oof_probs, threshold=median_thresh)
    # Replace thresholded P/R/F1 with exact fold-specific training-threshold predictions (zero leakage)
    metrics["precision"] = float(precision_score(y, oof_preds, zero_division=0))
    metrics["recall"] = float(recall_score(y, oof_preds, zero_division=0))
    metrics["f1"] = float(f1_score(y, oof_preds, zero_division=0))
    metrics["fold_auroc_mean"] = float(np.mean(fold_aurocs)) if fold_aurocs else float("nan")
    metrics["fold_auroc_std"] = float(np.std(fold_aurocs)) if fold_aurocs else float("nan")

    ci = question_cluster_bootstrap_ci(
        y, oof_probs, groups, n_boot=n_boot, seed=seed, boot_indices=boot_indices
    )
    metrics.update(ci)
    return metrics, oof_probs


def run_ood_transfer(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str = "logreg_l2",
    seed: int = 42,
    n_boot: int = 2000,
    boot_indices: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Train on entire source dataset and evaluate zero-shot on target OOD dataset."""
    X_tr = train_df[list(feature_cols)].to_numpy(dtype=float)
    y_tr = train_df["is_harmful"].to_numpy(dtype=int)
    X_te = test_df[list(feature_cols)].to_numpy(dtype=float)
    y_te = test_df["is_harmful"].to_numpy(dtype=int)
    q_te = test_df["question_id"].to_numpy()

    pipe = make_model(model_name, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X_tr, y_tr)
        tr_probs = pipe.predict_proba(X_tr)[:, 1]
        te_probs = pipe.predict_proba(X_te)[:, 1]

    thresh = select_f1_threshold(y_tr, tr_probs)
    metrics = compute_classification_metrics(y_te, te_probs, threshold=thresh)
    ci = question_cluster_bootstrap_ci(
        y_te, te_probs, q_te, n_boot=n_boot, seed=seed, boot_indices=boot_indices
    )
    metrics.update(ci)
    return metrics, te_probs


def compute_standardized_logreg_coefs(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    n_boot: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute standardized L2 LogReg coefficients with question-cluster bootstrap SEs."""
    X = df[list(feature_cols)].to_numpy(dtype=float)
    y = df["is_harmful"].to_numpy(dtype=int)
    qids = df["question_id"].to_numpy()

    pipe = make_model("logreg_l2", seed=seed)
    pipe.fit(X, y)
    base_coefs = pipe.named_steps["clf"].coef_[0]

    rng = np.random.default_rng(seed)
    unique_q = np.unique(qids)
    idx_lists = [np.where(qids == q)[0] for q in unique_q]
    n_q = len(idx_lists)

    boot_coefs: List[np.ndarray] = []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_q, size=n_q)
        row_idx = np.concatenate([idx_lists[i] for i in sampled])
        yt = y[row_idx]
        if len(np.unique(yt)) < 2:
            continue
        p = make_model("logreg_l2", seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p.fit(X[row_idx], yt)
        boot_coefs.append(p.named_steps["clf"].coef_[0])

    boot_arr = np.vstack(boot_coefs) if boot_coefs else np.zeros((1, len(feature_cols)))
    rows = []
    for i, col in enumerate(feature_cols):
        group = (
            "Depth"
            if col == "k"
            else "Geometric"
            if col.startswith("geo_")
            else "Prediction"
            if col.startswith("pred_")
            else "Spectral (Temporal)"
            if col.startswith("spec_temp_")
            else "Spectral (Token)"
            if col.startswith("spec_tok_")
            else "Auxiliary"
        )
        rows.append(
            {
                "feature": col,
                "group": group,
                "coef": float(base_coefs[i]),
                "abs_coef": float(abs(base_coefs[i])),
                "ci_lo": float(np.percentile(boot_arr[:, i], 2.5)),
                "ci_hi": float(np.percentile(boot_arr[:, i], 97.5)),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_coef", ascending=False).reset_index(drop=True)


def compute_univariate_feature_stats(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    """Compute univariate AUROC, harmful/safe means, and standardized Cohen's d per feature."""
    y = df["is_harmful"].to_numpy(dtype=int)
    rows = []
    for col in feature_cols:
        vals = df[col].to_numpy(dtype=float)
        mask = np.isfinite(vals)
        yv, vv = y[mask], vals[mask]
        if len(np.unique(yv)) < 2:
            continue
        auc = float(roc_auc_score(yv, vv))
        v_pos = vv[yv == 1]
        v_neg = vv[yv == 0]
        pooled_sd = float(np.sqrt(0.5 * (np.var(v_pos) + np.var(v_neg)) + 1e-12))
        cohen_d = float((np.mean(v_pos) - np.mean(v_neg)) / pooled_sd)
        rows.append(
            {
                "feature": col,
                "harmful_mean": float(np.mean(v_pos)),
                "safe_mean": float(np.mean(v_neg)),
                "cohen_d": cohen_d,
                "auroc": auc,
                "abs_auc_dev": abs(auc - 0.5),
            }
        )
    return pd.DataFrame(rows).sort_values("abs_auc_dev", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Full Evaluation Orchestrator
# ---------------------------------------------------------------------------

def run_full_evaluation(
    gsm8k_transitions_path: str | Path,
    math500_transitions_path: Optional[str | Path] = None,
    output_dir: str | Path = "outputs/phase2_results",
    models: Sequence[str] = ("logreg_l2", "gbdt", "mlp"),
    n_splits: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all Phase 2 CV ablations, paired bootstrap tests, and OOD transfer analyses."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_gsm_raw = pd.read_parquet(gsm8k_transitions_path)
    df_math_raw = pd.read_parquet(math500_transitions_path) if math500_transitions_path else None

    feature_sets = get_feature_sets()
    all_results: List[Dict[str, Any]] = []
    bootstrap_tests: List[Dict[str, Any]] = []
    saved_oof: Dict[str, pd.DataFrame] = {}

    # Evaluate GSM8K in both regimes: k >= 2 (primary) and k >= 4 (constant w=4 unconfounded)
    datasets_to_cv: List[Tuple[str, pd.DataFrame, int]] = [
        ("gsm8k_cv_k>=2", filter_regime(df_gsm_raw, min_k=2, only_correct_k=True), 2),
        ("gsm8k_cv_k>=4", filter_regime(df_gsm_raw, min_k=4, only_correct_k=True), 4),
    ]
    if df_math_raw is not None:
        datasets_to_cv.append(
            ("math500_cv_k>=2", filter_regime(df_math_raw, min_k=2, only_correct_k=True), 2)
        )
        datasets_to_cv.append(
            ("math500_cv_k>=4", filter_regime(df_math_raw, min_k=4, only_correct_k=True), 4)
        )

    # 1. Within-dataset strictly grouped 5-fold CV
    for eval_name, df_sub, min_k in datasets_to_cv:
        logger.info(
            "Running %d-fold grouped CV on %s (rows=%d, pos=%d, questions=%d)...",
            n_splits,
            eval_name,
            len(df_sub),
            int(df_sub["is_harmful"].sum()),
            df_sub["question_id"].nunique(),
        )
        if df_sub["is_harmful"].sum() < n_splits:
            logger.warning("Skipping %s: fewer positives than n_splits.", eval_name)
            continue

        oof_table = df_sub[["question_id", "dataset", "k", "y_k", "y_k_plus_1", "is_harmful"]].copy()
        split_draws = _build_cluster_bootstrap_indices(
            df_sub["is_harmful"].to_numpy(dtype=int),
            df_sub["question_id"].to_numpy(),
            n_boot=n_boot,
            seed=seed,
        )
        for model_name in models:
            probs_by_fset: Dict[str, np.ndarray] = {}
            for fset_name, cols in feature_sets.items():
                if not all(c in df_sub.columns for c in cols):
                    continue
                metrics, oof_p = run_grouped_cv(
                    df_sub,
                    feature_cols=cols,
                    model_name=model_name,
                    n_splits=n_splits,
                    seed=seed,
                    n_boot=n_boot,
                    boot_indices=split_draws,
                )
                probs_by_fset[fset_name] = oof_p
                oof_table[f"prob__{model_name}__{fset_name}"] = oof_p
                row = {
                    "eval_split": eval_name,
                    "min_k": min_k,
                    "model": model_name,
                    "feature_set": fset_name,
                    "n_features": len(cols),
                    **metrics,
                }
                all_results.append(row)

            # Paired bootstrap significance tests for key hypotheses
            pairs = [
                ("k_plus_geo_pred_spec", "k_plus_geo_pred", "Add Spectral to (k+Geo+Pred)"),
                ("k_plus_spec", "depth_only", "Spectral over Depth k"),
                ("k_plus_geo_pred_spec", "k_plus_geo", "Add Pred+Spec to (k+Geo)"),
                ("k_plus_geo_pred_spec", "k_plus_pred", "Add Geo+Spec to (k+Pred)"),
                ("k_plus_geo_pred_spec", "k_plus_ouro_gate", "Full Model vs Ouro Exit Gate"),
            ]
            for full_k, base_k, desc in pairs:
                if full_k in probs_by_fset and base_k in probs_by_fset:
                    bt = paired_question_bootstrap_test(
                        y_true=df_sub["is_harmful"].to_numpy(dtype=int),
                        prob_full=probs_by_fset[full_k],
                        prob_base=probs_by_fset[base_k],
                        question_ids=df_sub["question_id"].to_numpy(),
                        n_boot=n_boot,
                        seed=seed,
                        boot_indices=split_draws,
                    )
                    bootstrap_tests.append(
                        {
                            "eval_split": eval_name,
                            "min_k": min_k,
                            "model": model_name,
                            "comparison": desc,
                            "full_set": full_k,
                            "base_set": base_k,
                            **bt,
                        }
                    )

        saved_oof[eval_name] = oof_table
        oof_table.to_parquet(out_dir / f"oof_{eval_name.replace('>=', 'ge')}.parquet", index=False)

    # 2. Zero-Shot OOD Transfer (GSM8K -> MATH-500 and reverse MATH-500 -> GSM8K)
    if df_math_raw is not None:
        ood_pairs = [
            ("ood_gsm8k_to_math500_k>=2", df_gsm_raw, df_math_raw, 2),
            ("ood_gsm8k_to_math500_k>=4", df_gsm_raw, df_math_raw, 4),
            ("ood_math500_to_gsm8k_k>=2", df_math_raw, df_gsm_raw, 2),
        ]
        for eval_name, src_raw, tgt_raw, min_k in ood_pairs:
            tr_sub = filter_regime(src_raw, min_k=min_k, only_correct_k=True)
            te_sub = filter_regime(tgt_raw, min_k=min_k, only_correct_k=True)
            if tr_sub["is_harmful"].sum() < 5 or te_sub["is_harmful"].sum() < 5:
                continue

            logger.info(
                "Running OOD transfer %s (train=%d/%d pos, test=%d/%d pos)...",
                eval_name,
                int(tr_sub["is_harmful"].sum()),
                len(tr_sub),
                int(te_sub["is_harmful"].sum()),
                len(te_sub),
            )
            oof_table = te_sub[["question_id", "dataset", "k", "y_k", "y_k_plus_1", "is_harmful"]].copy()
            ood_draws = _build_cluster_bootstrap_indices(
                te_sub["is_harmful"].to_numpy(dtype=int),
                te_sub["question_id"].to_numpy(),
                n_boot=n_boot,
                seed=seed,
            )
            for model_name in models:
                probs_by_fset = {}
                for fset_name, cols in feature_sets.items():
                    if not all(c in tr_sub.columns and c in te_sub.columns for c in cols):
                        continue
                    metrics, te_p = run_ood_transfer(
                        tr_sub,
                        te_sub,
                        feature_cols=cols,
                        model_name=model_name,
                        seed=seed,
                        n_boot=n_boot,
                        boot_indices=ood_draws,
                    )
                    probs_by_fset[fset_name] = te_p
                    oof_table[f"prob__{model_name}__{fset_name}"] = te_p
                    all_results.append(
                        {
                            "eval_split": eval_name,
                            "min_k": min_k,
                            "model": model_name,
                            "feature_set": fset_name,
                            "n_features": len(cols),
                            **metrics,
                        }
                    )

                for full_k, base_k, desc in (
                    ("k_plus_geo_pred_spec", "k_plus_geo_pred", "Add Spectral to (k+Geo+Pred)"),
                    ("k_plus_spec", "depth_only", "Spectral over Depth k"),
                    ("k_plus_geo_pred_spec", "k_plus_ouro_gate", "Full Model vs Ouro Exit Gate"),
                ):
                    if full_k in probs_by_fset and base_k in probs_by_fset:
                        bt = paired_question_bootstrap_test(
                            y_true=te_sub["is_harmful"].to_numpy(dtype=int),
                            prob_full=probs_by_fset[full_k],
                            prob_base=probs_by_fset[base_k],
                            question_ids=te_sub["question_id"].to_numpy(),
                            n_boot=n_boot,
                            seed=seed,
                            boot_indices=ood_draws,
                        )
                        bootstrap_tests.append(
                            {
                                "eval_split": eval_name,
                                "min_k": min_k,
                                "model": model_name,
                                "comparison": desc,
                                "full_set": full_k,
                                "base_set": base_k,
                                **bt,
                            }
                        )

            saved_oof[eval_name] = oof_table
            oof_table.to_parquet(out_dir / f"oof_{eval_name.replace('>=', 'ge')}.parquet", index=False)

    # 3. Standardized Feature Coefficients & Univariate Diagnostics (GSM8K k>=2 and k>=4)
    full_cols = feature_sets["k_plus_geo_pred_spec"]
    gsm_k2 = filter_regime(df_gsm_raw, min_k=2, only_correct_k=True)
    gsm_k4 = filter_regime(df_gsm_raw, min_k=4, only_correct_k=True)
    coef_k2 = compute_standardized_logreg_coefs(gsm_k2, full_cols, n_boot=min(500, n_boot), seed=seed)
    coef_k4 = compute_standardized_logreg_coefs(gsm_k4, full_cols, n_boot=min(500, n_boot), seed=seed)
    uni_k2 = compute_univariate_feature_stats(gsm_k2, full_cols + ["ouro_gate_logit_k"])
    uni_k4 = compute_univariate_feature_stats(gsm_k4, full_cols + ["ouro_gate_logit_k"])

    coef_k2.to_csv(out_dir / "logreg_coefs_gsm8k_kge2.csv", index=False)
    coef_k4.to_csv(out_dir / "logreg_coefs_gsm8k_kge4.csv", index=False)
    uni_k2.to_csv(out_dir / "univariate_stats_gsm8k_kge2.csv", index=False)
    uni_k4.to_csv(out_dir / "univariate_stats_gsm8k_kge4.csv", index=False)

    # Save master CSV tables & summary JSON
    results_df = pd.DataFrame(all_results)
    boot_df = pd.DataFrame(bootstrap_tests)
    results_df.to_csv(out_dir / "ablation_results.csv", index=False)
    boot_df.to_csv(out_dir / "bootstrap_significance.csv", index=False)

    report_md = format_phase2_markdown_report(results_df, boot_df, coef_k4)
    (out_dir / "phase2_report.md").write_text(report_md, encoding="utf-8")
    print(report_md)

    return {
        "results_df": results_df,
        "boot_df": boot_df,
        "coef_k2": coef_k2,
        "coef_k4": coef_k4,
        "uni_k2": uni_k2,
        "uni_k4": uni_k4,
        "output_dir": str(out_dir),
    }


def format_phase2_markdown_report(
    results_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    coef_k4: pd.DataFrame,
) -> str:
    """Format a concise, paper-ready Markdown summary of Phase 2 results."""
    lines = ["# Phase 2 Evaluation Summary — Harmful Transition Prediction\n"]

    key_fsets = [
        "depth_only",
        "k_plus_ouro_gate",
        "k_plus_geo",
        "k_plus_pred",
        "k_plus_geo_pred",
        "k_plus_spec_temp",
        "k_plus_spec_tok",
        "k_plus_spec",
        "k_plus_geo_pred_spec",
    ]

    for split in results_df["eval_split"].unique():
        lines.append(f"## {split}")
        sub = results_df[
            (results_df["eval_split"] == split) & (results_df["feature_set"].isin(key_fsets))
        ]
        for model in sub["model"].unique():
            msub = sub[sub["model"] == model]
            lines.append(f"\n### Model: `{model}`")
            lines.append(
                "| Feature Set | AUROC [95% CI] | AUPRC | Prec | Rec | F1 | Brier | ECE |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            for _, r in msub.iterrows():
                lines.append(
                    f"| `{r['feature_set']}` | "
                    f"**{r['auroc']:.3f}** [{r['auroc_ci_lo']:.3f}, {r['auroc_ci_hi']:.3f}] | "
                    f"{r['auprc']:.3f} | {r['precision']:.3f} | {r['recall']:.3f} | "
                    f"{r['f1']:.3f} | {r['brier']:.4f} | {r['ece']:.4f} |"
                )
        lines.append("")

    if not boot_df.empty:
        lines.append("## Paired Question-Cluster Bootstrap Significance Tests")
        lines.append(
            "| Split | Model | Comparison | ΔAUROC [95% CI] | p (1-sided) | ΔAUPRC |"
        )
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: |")
        primary_bt = boot_df[
            boot_df["comparison"].isin(
                ["Add Spectral to (k+Geo+Pred)", "Spectral over Depth k", "Full Model vs Ouro Exit Gate"]
            )
        ]
        for _, r in primary_bt.iterrows():
            lines.append(
                f"| `{r['eval_split']}` | `{r['model']}` | {r['comparison']} | "
                f"{r['delta_auroc']:+.4f} [{r['delta_auroc_ci_lo']:+.4f}, {r['delta_auroc_ci_hi']:+.4f}] | "
                f"{r['p_one_sided_auroc']:.4f} | {r['delta_auprc']:+.4f} |"
            )
        lines.append("")

    if not coef_k4.empty:
        lines.append("## Top Standardized Coefficients (GSM8K `k >= 4`, Unconfounded Window `w = 4`)")
        lines.append("| Feature | Group | Std Coef | 95% CI |")
        lines.append("| :--- | :--- | :---: | :---: |")
        for _, r in coef_k4.head(10).iterrows():
            lines.append(
                f"| `{r['feature']}` | {r['group']} | {r['coef']:+.4f} | "
                f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Train & evaluate harmful-transition predictors.")
    parser.add_argument("--gsm8k", type=str, required=True, help="Path to GSM8K transitions.parquet")
    parser.add_argument("--math500", type=str, default=None, help="Optional path to MATH-500 transitions.parquet")
    parser.add_argument("--output-dir", type=str, default="outputs/phase2_results")
    parser.add_argument("--models", type=str, nargs="+", default=["logreg_l2", "gbdt", "mlp"])
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_full_evaluation(
        gsm8k_transitions_path=args.gsm8k,
        math500_transitions_path=args.math500,
        output_dir=args.output_dir,
        models=args.models,
        n_splits=args.n_splits,
        n_boot=args.n_boot,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
