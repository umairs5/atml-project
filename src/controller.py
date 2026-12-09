"""Phase 3 (Proposal Section IV): Offline Inference-Time Stopping Controller Simulation.

Evaluates whether predicted harmful-transition risk `p_hat(q, k)` can guide an
inference-time stopping policy that saves recurrent depth and/or improves accuracy
over fixed-depth inference and simpler stopping baselines.

Strict Zero-Leakage Guarantee:
- On within-dataset GSM8K-500 evaluation, risk scores `p_hat(q, k)` for question `q`
  are produced strictly by a model trained on the OTHER 4 folds (disjoint `question_id`s).
- On OOD transfer (GSM8K-500 -> MATH-500), risk scores are produced by a model trained
  exclusively on GSM8K-500.
- At test time, the controller NEVER observes `y_k` or `y_{k+1}` — it acts purely on
  features available up to depth `k`, and we evaluate real end-to-end accuracy across
  all questions (both initially correct and initially wrong).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.train_eval import get_feature_sets, make_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def score_all_rows_oof(
    transitions_df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str = "logreg_l2",
    min_k: int = 2,
    n_splits: int = 5,
    seed: int = 42,
    train_only_correct: bool = True,
) -> pd.Series:
    """Produce strictly out-of-fold risk scores for ALL rows with `k >= min_k`.

    Folds are grouped strictly by `question_id`. Inside each fold, the model trains
    on `y_k == 1` rows (if `train_only_correct=True`) from training questions, and
    predicts risk on ALL rows (`y_k == 0` and `y_k == 1`) of held-out questions.
    """
    sub = transitions_df[transitions_df["k"] >= min_k].copy()

    # Stratify question groups by whether each question ever had a harmful transition
    q_labels = sub.groupby("question_id")["is_harmful"].max().reset_index()
    qids = q_labels["question_id"].to_numpy()
    q_y = q_labels["is_harmful"].to_numpy(dtype=int)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = pd.Series(np.nan, index=sub.index, dtype=float)

    for fold_idx, (tr_q_idx, va_q_idx) in enumerate(cv.split(qids.reshape(-1, 1), q_y, qids)):
        tr_q_set = set(qids[tr_q_idx])
        va_q_set = set(qids[va_q_idx])
        assert tr_q_set.isdisjoint(va_q_set), "LEAKAGE: overlapping question_ids in controller CV!"

        tr_mask = sub["question_id"].isin(tr_q_set)
        if train_only_correct:
            tr_mask = tr_mask & (sub["y_k"] == 1)
        va_mask = sub["question_id"].isin(va_q_set)

        tr_df = sub.loc[tr_mask]
        va_df = sub.loc[va_mask]
        if tr_df["is_harmful"].nunique() < 2:
            scores.loc[va_mask] = float(tr_df["is_harmful"].mean())
            continue

        pipe = make_model(model_name, seed=seed + fold_idx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(
                tr_df[list(feature_cols)].to_numpy(dtype=float),
                tr_df["is_harmful"].to_numpy(dtype=int),
            )
            va_probs = pipe.predict_proba(va_df[list(feature_cols)].to_numpy(dtype=float))[:, 1]
        scores.loc[va_mask] = va_probs

    return scores


def score_all_rows_ood(
    train_transitions_df: pd.DataFrame,
    test_transitions_df: pd.DataFrame,
    feature_cols: Sequence[str],
    model_name: str = "logreg_l2",
    min_k: int = 2,
    seed: int = 42,
    train_only_correct: bool = True,
) -> pd.Series:
    """Train controller risk model on source dataset and score ALL target rows (`k >= min_k`)."""
    tr_sub = train_transitions_df[train_transitions_df["k"] >= min_k].copy()
    if train_only_correct:
        tr_sub = tr_sub[tr_sub["y_k"] == 1].copy()
    te_sub = test_transitions_df[test_transitions_df["k"] >= min_k].copy()

    pipe = make_model(model_name, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(
            tr_sub[list(feature_cols)].to_numpy(dtype=float),
            tr_sub["is_harmful"].to_numpy(dtype=int),
        )
        te_probs = pipe.predict_proba(te_sub[list(feature_cols)].to_numpy(dtype=float))[:, 1]
    return pd.Series(te_probs, index=te_sub.index, dtype=float)


def simulate_stopping_curve(
    per_depth_df: pd.DataFrame,
    risk_scores_df: pd.DataFrame,
    score_col: str,
    k_min: int = 3,
    k_max: int = 8,
    n_thresholds: int = 41,
) -> pd.DataFrame:
    """Simulate a threshold stopping policy: stop at earliest `k in [k_min, k_max-1]`
    with `score(q, k) >= tau`, else run to `k_max`.

    Returns a DataFrame tracing (threshold, mean_depth, accuracy, pct_stopped_early).
    """
    # Pivot correctness y_{q, k} -> shape (Q, K)
    y_piv = per_depth_df.pivot(index="question_id", columns="k", values="y_k").sort_index()
    s_piv = risk_scores_df.pivot(index="question_id", columns="k", values=score_col).reindex(y_piv.index)

    decision_ks = [k for k in range(k_min, k_max) if k in s_piv.columns and k in y_piv.columns]
    y_mat = y_piv[[k for k in range(k_min, k_max + 1)]].to_numpy(dtype=int)
    s_mat = s_piv[decision_ks].to_numpy(dtype=float)

    finite_scores = s_mat[np.isfinite(s_mat)]
    if len(finite_scores) == 0:
        return pd.DataFrame(columns=["threshold", "mean_depth", "accuracy", "pct_stopped_early"])

    # Sweep quantiles plus endpoints (-inf -> always stop at k_min, +inf -> always run to k_max)
    quantiles = np.linspace(0.0, 1.0, n_thresholds)
    thresholds = np.unique(np.concatenate([
        [float(finite_scores.min()) - 1e-6],
        np.quantile(finite_scores, quantiles),
        [float(finite_scores.max()) + 1e-6],
    ]))

    n_q = y_mat.shape[0]
    rows: List[Dict[str, float]] = []
    for tau in thresholds:
        chosen_depths = np.full(n_q, k_max, dtype=int)
        chosen_correct = y_mat[:, -1].copy()  # default: depth k_max

        for q_i in range(n_q):
            for idx, k in enumerate(decision_ks):
                val = s_mat[q_i, idx]
                if np.isfinite(val) and val >= tau:
                    chosen_depths[q_i] = k
                    chosen_correct[q_i] = y_mat[q_i, idx]
                    break

        rows.append(
            {
                "threshold": float(tau),
                "mean_depth": float(chosen_depths.mean()),
                "accuracy": float(chosen_correct.mean()),
                "pct_stopped_early": float((chosen_depths < k_max).mean()),
            }
        )

    return pd.DataFrame(rows).sort_values("mean_depth").reset_index(drop=True)


def compute_fixed_depth_and_oracle_baselines(
    per_depth_df: pd.DataFrame,
    k_min: int = 3,
    k_max: int = 8,
) -> Dict[str, Any]:
    """Compute fixed-depth accuracy curve and oracle early-stopping ceiling."""
    fixed_rows = []
    for k, grp in per_depth_df.groupby("k"):
        fixed_rows.append(
            {
                "k": int(k),
                "mean_depth": float(k),
                "accuracy": float(grp["y_k"].mean()),
                "n_correct": int(grp["y_k"].sum()),
                "n_total": int(len(grp)),
            }
        )
    fixed_df = pd.DataFrame(fixed_rows).sort_values("k").reset_index(drop=True)

    # Oracle ceiling: stops at earliest k in [k_min..k_max] where y_k == 1 (else k_max)
    y_piv = per_depth_df.pivot(index="question_id", columns="k", values="y_k")
    ks = [k for k in range(k_min, k_max + 1) if k in y_piv.columns]
    y_mat = y_piv[ks].to_numpy(dtype=int)
    oracle_depths = []
    oracle_corr = []
    for row in y_mat:
        hits = np.where(row == 1)[0]
        if len(hits) > 0:
            oracle_depths.append(ks[int(hits[0])])
            oracle_corr.append(1)
        else:
            oracle_depths.append(k_max)
            oracle_corr.append(0)

    return {
        "fixed_df": fixed_df,
        "oracle_mean_depth": float(np.mean(oracle_depths)),
        "oracle_accuracy": float(np.mean(oracle_corr)),
    }


def run_controller_experiments(
    gsm8k_per_depth_path: str | Path,
    gsm8k_transitions_path: str | Path,
    math500_per_depth_path: Optional[str | Path] = None,
    math500_transitions_path: Optional[str | Path] = None,
    output_dir: str | Path = "outputs/phase2_results",
    k_min: int = 3,
    model_name: str = "logreg_l2",
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run offline inference-time controller simulations on GSM8K-500 (OOF) and MATH-500 (OOD)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gsm_pd = pd.read_parquet(gsm8k_per_depth_path)
    gsm_tr = pd.read_parquet(gsm8k_transitions_path)
    feature_sets = get_feature_sets()

    controllers = [
        ("geo_pred", feature_sets["k_plus_geo_pred"]),
        ("spectral", feature_sets["k_plus_spec"]),
        ("geo_pred_spectral", feature_sets["k_plus_geo_pred_spec"]),
    ]

    # 1. GSM8K-500 strictly OOF controller simulation
    gsm_scores = gsm_tr[gsm_tr["k"] >= 2][["question_id", "k", "ouro_gate_logit_k"]].copy()
    for cname, cols in controllers:
        gsm_scores[f"risk__{cname}"] = score_all_rows_oof(
            gsm_tr,
            feature_cols=cols,
            model_name=model_name,
            min_k=2,
            n_splits=n_splits,
            seed=seed,
        )

    gsm_baselines = compute_fixed_depth_and_oracle_baselines(gsm_pd, k_min=k_min, k_max=8)
    gsm_curves: List[pd.DataFrame] = []
    for cname, col in (
        ("Ouro Exit Gate", "ouro_gate_logit_k"),
        ("k + Geo + Pred", "risk__geo_pred"),
        ("k + Spectral", "risk__spectral"),
        ("k + Geo + Pred + Spectral", "risk__geo_pred_spectral"),
    ):
        curve = simulate_stopping_curve(gsm_pd, gsm_scores, score_col=col, k_min=k_min, k_max=8)
        curve["controller"] = cname
        curve["eval_split"] = "gsm8k_oof"
        gsm_curves.append(curve)

    all_curves = list(gsm_curves)
    summary: Dict[str, Any] = {
        "gsm8k_oof": {
            "k_min": k_min,
            "fixed_k_max_acc": float(gsm_baselines["fixed_df"].loc[gsm_baselines["fixed_df"]["k"] == 8, "accuracy"].iloc[0]),
            "fixed_k4_acc": float(gsm_baselines["fixed_df"].loc[gsm_baselines["fixed_df"]["k"] == 4, "accuracy"].iloc[0]),
            "oracle_acc": gsm_baselines["oracle_accuracy"],
            "oracle_mean_depth": gsm_baselines["oracle_mean_depth"],
            "best_by_controller": {},
        }
    }
    for c_df in gsm_curves:
        cname = str(c_df["controller"].iloc[0])
        best_row = c_df.loc[c_df["accuracy"].idxmax()]
        summary["gsm8k_oof"]["best_by_controller"][cname] = {
            "best_accuracy": float(best_row["accuracy"]),
            "mean_depth_at_best": float(best_row["mean_depth"]),
            "pct_stopped_early": float(best_row["pct_stopped_early"]),
        }

    # 2. OOD MATH-500 controller simulation (models trained strictly on GSM8K-500)
    if math500_per_depth_path and math500_transitions_path:
        math_pd = pd.read_parquet(math500_per_depth_path)
        math_tr = pd.read_parquet(math500_transitions_path)
        math_scores = math_tr[math_tr["k"] >= 2][["question_id", "k", "ouro_gate_logit_k"]].copy()
        for cname, cols in controllers:
            math_scores[f"risk__{cname}"] = score_all_rows_ood(
                gsm_tr,
                math_tr,
                feature_cols=cols,
                model_name=model_name,
                min_k=2,
                seed=seed,
            )

        math_baselines = compute_fixed_depth_and_oracle_baselines(math_pd, k_min=k_min, k_max=8)
        math_curves: List[pd.DataFrame] = []
        for cname, col in (
            ("Ouro Exit Gate", "ouro_gate_logit_k"),
            ("k + Geo + Pred", "risk__geo_pred"),
            ("k + Spectral", "risk__spectral"),
            ("k + Geo + Pred + Spectral", "risk__geo_pred_spectral"),
        ):
            curve = simulate_stopping_curve(math_pd, math_scores, score_col=col, k_min=k_min, k_max=8)
            curve["controller"] = cname
            curve["eval_split"] = "math500_ood"
            math_curves.append(curve)

        all_curves.extend(math_curves)
        summary["math500_ood"] = {
            "k_min": k_min,
            "fixed_k_max_acc": float(math_baselines["fixed_df"].loc[math_baselines["fixed_df"]["k"] == 8, "accuracy"].iloc[0]),
            "fixed_k4_acc": float(math_baselines["fixed_df"].loc[math_baselines["fixed_df"]["k"] == 4, "accuracy"].iloc[0]),
            "oracle_acc": math_baselines["oracle_accuracy"],
            "oracle_mean_depth": math_baselines["oracle_mean_depth"],
            "best_by_controller": {},
        }
        for c_df in math_curves:
            cname = str(c_df["controller"].iloc[0])
            best_row = c_df.loc[c_df["accuracy"].idxmax()]
            summary["math500_ood"]["best_by_controller"][cname] = {
                "best_accuracy": float(best_row["accuracy"]),
                "mean_depth_at_best": float(best_row["mean_depth"]),
                "pct_stopped_early": float(best_row["pct_stopped_early"]),
            }

    curves_df = pd.concat(all_curves, ignore_index=True)
    curves_df.to_csv(out_dir / "controller_pareto_curves.csv", index=False)
    with open(out_dir / "controller_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved controller simulation results to %s", out_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Offline inference-time stopping controller.")
    parser.add_argument("--gsm8k-per-depth", type=str, required=True)
    parser.add_argument("--gsm8k-transitions", type=str, required=True)
    parser.add_argument("--math500-per-depth", type=str, default=None)
    parser.add_argument("--math500-transitions", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/phase2_results")
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--model", type=str, default="logreg_l2")
    args = parser.parse_args()

    summary = run_controller_experiments(
        gsm8k_per_depth_path=args.gsm8k_per_depth,
        gsm8k_transitions_path=args.gsm8k_transitions,
        math500_per_depth_path=args.math500_per_depth,
        math500_transitions_path=args.math500_transitions,
        output_dir=args.output_dir,
        k_min=args.k_min,
        model_name=args.model,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
