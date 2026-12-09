"""Publication-quality figures for Phase 2 & Phase 3 ATML Report.

Generates 5 crisp 300-DPI PNG (and vector PDF) figures:
  1. fig1_depth_accuracy_and_transitions: Accuracy vs depth k (with 95% Wilson CIs)
     and conditional harmful transition rate P(y_{k+1}=0 | y_k=1) across k -> k+1.
  2. fig2_ablation_auroc: Controlled ablation AUROC comparison with 95% question-cluster
     bootstrap error bars (GSM8K CV and GSM8K -> MATH-500 OOD transfer).
  3. fig3_roc_pr_calibration: 3-panel ROC, Precision-Recall, and Calibration Reliability
     curves comparing Depth k, k+Geo+Pred, k+Spectral, and k+Geo+Pred+Spectral.
  4. fig4_feature_importance: Top standardized L2 Logistic Regression coefficients
     (with 95% bootstrap CIs) on the unconfounded k >= 4 window, color-coded by group.
  5. fig5_controller_pareto: Offline inference-time stopping controller Pareto frontier
     (Accuracy vs Mean Recurrent Depth k) vs fixed-depth and Ouro exit-gate baselines.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Colorblind-friendly publication palette (Okabe-Ito inspired)
COLORS = {
    "Depth": "#7F7F7F",
    "Geometric": "#0072B2",
    "Prediction": "#E69F00",
    "Spectral (Temporal)": "#D55E00",
    "Spectral (Token)": "#CC79A7",
    "Full": "#009E73",
    "Ouro Gate": "#56B4E9",
    "GSM8K": "#0072B2",
    "MATH-500": "#D55E00",
}


def _configure_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.fontsize": 9.0,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s (.png & .pdf)", out_dir / stem)


def _wilson_ci(k_succ: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k_succ / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


# ---------------------------------------------------------------------------
# Figure 1: Depth Accuracy & Harmful Transition Rate
# ---------------------------------------------------------------------------

def plot_depth_accuracy_and_transitions(
    gsm_per_depth: pd.DataFrame,
    gsm_transitions: pd.DataFrame,
    out_dir: Path,
    math_per_depth: Optional[pd.DataFrame] = None,
    math_transitions: Optional[pd.DataFrame] = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Panel A: Accuracy vs Recurrent Depth k
    ax = axes[0]
    datasets = [("GSM8K-500", gsm_per_depth, COLORS["GSM8K"], "o")]
    if math_per_depth is not None:
        datasets.append(("MATH-500", math_per_depth, COLORS["MATH-500"], "s"))

    for label, df_d, color, marker in datasets:
        ks, accs, lo_errs, hi_errs = [], [], [], []
        for k, grp in df_d.groupby("k"):
            n = len(grp)
            c = int(grp["y_k"].sum())
            p = c / n
            lo, hi = _wilson_ci(c, n)
            ks.append(int(k))
            accs.append(100.0 * p)
            lo_errs.append(100.0 * (p - lo))
            hi_errs.append(100.0 * (hi - p))
        ax.errorbar(
            ks,
            accs,
            yerr=[lo_errs, hi_errs],
            marker=marker,
            color=color,
            linewidth=2.0,
            capsize=3.5,
            label=f"{label} (n={df_d['question_id'].nunique()})",
        )

    ax.axvline(4, color="#555555", linestyle=":", linewidth=1.3, label="Trained depth (k = 4)")
    ax.set_xlabel("Recurrent Depth k")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) Accuracy vs. Recurrent Depth k")
    ax.set_xticks(range(1, 9))
    ax.legend(loc="lower right")

    # Panel B: Harmful transition rate P(y_{k+1}=0 | y_k=1) across k -> k+1
    ax = axes[1]
    t_datasets = [("GSM8K-500", gsm_transitions, COLORS["GSM8K"])]
    if math_transitions is not None:
        t_datasets.append(("MATH-500", math_transitions, COLORS["MATH-500"]))

    steps = sorted(gsm_transitions["k"].unique())
    x = np.arange(len(steps))
    width = 0.36 if len(t_datasets) == 2 else 0.55

    for idx, (label, df_t, color) in enumerate(t_datasets):
        rates, lo_e, hi_e = [], [], []
        for k in steps:
            sub = df_t[(df_t["k"] == k) & (df_t["y_k"] == 1)]
            n = len(sub)
            h = int(sub["is_harmful"].sum())
            p = (h / n) if n > 0 else 0.0
            lo, hi = _wilson_ci(h, n)
            rates.append(100.0 * p)
            lo_e.append(100.0 * (p - lo))
            hi_e.append(100.0 * (hi - p))
        offset = (idx - 0.5 * (len(t_datasets) - 1)) * width
        ax.bar(
            x + offset,
            rates,
            width=width,
            color=color,
            alpha=0.85,
            yerr=[lo_e, hi_e],
            capsize=3,
            label=label,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(k)}→{int(k)+1}" for k in steps])
    ax.set_xlabel("Recurrent Transition (k → k+1)")
    ax.set_ylabel("Harmful Transition Rate P(y_{k+1}=0 | y_k=1) (%)")
    ax.set_title("(b) Harmful Reasoning Update Rate by Transition")
    ax.legend(loc="upper right")

    _save_fig(fig, out_dir, "fig1_depth_accuracy_and_transitions")


# ---------------------------------------------------------------------------
# Figure 2: Controlled Ablation AUROC Comparison
# ---------------------------------------------------------------------------

def plot_ablation_auroc(
    ablation_df: pd.DataFrame,
    out_dir: Path,
    model_name: str = "logreg_l2",
) -> None:
    fset_order = [
        ("depth_only", "Depth k only", COLORS["Depth"]),
        ("k_plus_ouro_gate", "k + Ouro Exit Gate", COLORS["Ouro Gate"]),
        ("k_plus_geo", "k + Geometric", COLORS["Geometric"]),
        ("k_plus_pred", "k + Prediction", COLORS["Prediction"]),
        ("k_plus_geo_pred", "k + Geo + Pred (Baseline)", "#2C5AA0"),
        ("k_plus_spec_temp", "k + Spectral (Temporal)", COLORS["Spectral (Temporal)"]),
        ("k_plus_spec_tok", "k + Spectral (Token)", COLORS["Spectral (Token)"]),
        ("k_plus_spec", "k + Spectral (All)", "#B22222"),
        ("k_plus_geo_pred_spec", "k + Geo + Pred + Spectral", COLORS["Full"]),
    ]

    candidate_splits = [
        ("gsm8k_cv_k>=2", "GSM8K-500 Grouped 5-Fold CV (k ≥ 2)"),
        ("ood_gsm8k_to_math500_k>=2", "OOD Transfer: GSM8K → MATH-500 (k ≥ 2)"),
    ]
    available_splits = [
        (s, title)
        for s, title in candidate_splits
        if ((ablation_df["eval_split"] == s) & (ablation_df["model"] == model_name)).any()
    ]
    if not available_splits:
        return

    fig, axes = plt.subplots(1, len(available_splits), figsize=(6.2 * len(available_splits), 4.8), sharey=True)
    if len(available_splits) == 1:
        axes = [axes]

    for ax, (split_name, title) in zip(axes, available_splits):
        sub = ablation_df[
            (ablation_df["eval_split"] == split_name) & (ablation_df["model"] == model_name)
        ].set_index("feature_set")

        labels, vals, lo_e, hi_e, cols = [], [], [], [], []
        for fkey, flabel, fcol in fset_order:
            if fkey not in sub.index:
                continue
            r = sub.loc[fkey]
            auc = float(r["auroc"])
            lo = float(r["auroc_ci_lo"])
            hi = float(r["auroc_ci_hi"])
            labels.append(flabel)
            vals.append(auc)
            lo_e.append(max(0.0, auc - lo))
            hi_e.append(max(0.0, hi - auc))
            cols.append(fcol)

        y_pos = np.arange(len(labels))
        ax.barh(y_pos, vals, color=cols, alpha=0.88, height=0.65)
        ax.errorbar(vals, y_pos, xerr=[lo_e, hi_e], fmt="none", ecolor="#222222", capsize=3, linewidth=1.2)
        ax.axvline(0.5, color="#888888", linestyle="--", linewidth=1.0)
        if "k_plus_geo_pred" in sub.index:
            ax.axvline(float(sub.loc["k_plus_geo_pred", "auroc"]), color="#2C5AA0", linestyle=":", linewidth=1.2)

        for yi, v in enumerate(vals):
            ax.text(v + hi_e[yi] + 0.008, yi, f"{v:.3f}", va="center", fontsize=8.8)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("AUROC (with 95% Question-Bootstrap CI)")
        ax.set_title(title)
        ax.set_xlim(0.42, min(1.0, max(vals) + max(hi_e) + 0.08))

    _save_fig(fig, out_dir, f"fig2_ablation_auroc_{model_name}")


# ---------------------------------------------------------------------------
# Figure 3: ROC, Precision-Recall, and Calibration Reliability Diagram
# ---------------------------------------------------------------------------

def plot_roc_pr_calibration(
    oof_df: pd.DataFrame,
    out_dir: Path,
    model_name: str = "logreg_l2",
    split_label: str = "GSM8K-500 (5-Fold Grouped CV, k ≥ 2)",
    stem: str = "fig3_roc_pr_calibration",
) -> None:
    specs = [
        ("depth_only", "Depth k only", COLORS["Depth"], ":"),
        ("k_plus_geo_pred", "k + Geo + Pred", COLORS["Geometric"], "--"),
        ("k_plus_spec", "k + Spectral", COLORS["Spectral (Temporal)"], "-."),
        ("k_plus_geo_pred_spec", "k + Geo + Pred + Spectral", COLORS["Full"], "-"),
    ]
    y = oof_df["is_harmful"].to_numpy(dtype=int)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    # Panel A: ROC Curve
    ax_roc, ax_pr, ax_cal = axes
    for fkey, label, color, ls in specs:
        col = f"prob__{model_name}__{fkey}"
        if col not in oof_df.columns:
            continue
        p = oof_df[col].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2.0, label=f"{label} ({auc:.3f})")

        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=2.0, label=f"{label} ({ap:.3f})")

        # Calibration curve using 8 quantile bins so sparse tail probabilities stay well-populated
        n_bins = 8
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(p, qs))
        if len(edges) >= 3:
            mean_p, emp_y = [], []
            for i in range(len(edges) - 1):
                lo, hi = edges[i], edges[i + 1]
                mask = (p >= lo) & (p <= hi) if i == len(edges) - 2 else (p >= lo) & (p < hi)
                if mask.sum() >= 5:
                    mean_p.append(float(p[mask].mean()))
                    emp_y.append(float(y[mask].mean()))
            if mean_p:
                ax_cal.plot(mean_p, emp_y, marker="o", color=color, linestyle=ls, linewidth=1.8, markersize=4.5, label=label)

    ax_roc.plot([0, 1], [0, 1], color="#AAAAAA", linestyle="--", linewidth=1.0)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("(a) ROC Curve")
    ax_roc.legend(loc="lower right")

    ax_pr.axhline(y.mean(), color="#AAAAAA", linestyle="--", linewidth=1.0, label=f"Prevalence ({y.mean():.3f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("(b) Precision-Recall Curve")
    ax_pr.legend(loc="upper right")

    max_cal = min(0.65, max(0.25, float(oof_df[[c for c in oof_df.columns if c.startswith(f"prob__{model_name}__")]].max().max()) * 1.05))
    ax_cal.plot([0, max_cal], [0, max_cal], color="#888888", linestyle="--", linewidth=1.0, label="Perfect calibration")
    ax_cal.set_xlim(0.0, max_cal)
    ax_cal.set_ylim(0.0, max_cal)
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Harmful Frequency")
    ax_cal.set_title("(c) Calibration (Quantile Bins)")
    ax_cal.legend(loc="upper left")

    fig.suptitle(split_label, y=1.02, fontsize=12, fontweight="bold")
    _save_fig(fig, out_dir, stem)


# ---------------------------------------------------------------------------
# Figure 4: Standardized Logistic Regression Coefficients (k >= 4 Unconfounded)
# ---------------------------------------------------------------------------

def plot_feature_importance(coef_df: pd.DataFrame, out_dir: Path, top_n: int = 14) -> None:
    sub = coef_df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))

    y_pos = np.arange(len(sub))
    vals = sub["coef"].to_numpy(dtype=float)
    lo_e = np.maximum(0.0, vals - sub["ci_lo"].to_numpy(dtype=float))
    hi_e = np.maximum(0.0, sub["ci_hi"].to_numpy(dtype=float) - vals)
    cols = [COLORS.get(g, "#666666") for g in sub["group"]]

    ax.barh(y_pos, vals, color=cols, alpha=0.88, height=0.65)
    ax.errorbar(vals, y_pos, xerr=[lo_e, hi_e], fmt="none", ecolor="#222222", capsize=3, linewidth=1.1)
    ax.axvline(0.0, color="#333333", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Log-Odds Coefficient (95% Question-Bootstrap CI)")
    ax.set_title("Top Predictors of Harmful Updates (GSM8K, k ≥ 4 Unconfounded Window)")

    # Group legend
    handles = []
    seen = set()
    for g in sub["group"]:
        if g not in seen:
            seen.add(g)
            handles.append(plt.Rectangle((0, 0), 1, 1, color=COLORS.get(g, "#666666"), label=g))
    ax.legend(handles=handles, loc="lower right", title="Feature Group")

    _save_fig(fig, out_dir, "fig4_feature_importance_kge4")


# ---------------------------------------------------------------------------
# Figure 5: Offline Inference-Time Controller Pareto Frontier
# ---------------------------------------------------------------------------

def plot_controller_pareto(
    curves_df: pd.DataFrame,
    gsm_per_depth: pd.DataFrame,
    out_dir: Path,
    math_per_depth: Optional[pd.DataFrame] = None,
) -> None:
    panels = [("gsm8k_oof", "GSM8K-500 (Out-of-Fold)", gsm_per_depth)]
    if math_per_depth is not None and (curves_df["eval_split"] == "math500_ood").any():
        panels.append(("math500_ood", "MATH-500 (Zero-Shot OOD from GSM8K)", math_per_depth))

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.6))
    if len(panels) == 1:
        axes = [axes]

    style_map = {
        "Ouro Exit Gate": (COLORS["Ouro Gate"], ":"),
        "k + Geo + Pred": (COLORS["Geometric"], "--"),
        "k + Spectral": (COLORS["Spectral (Temporal)"], "-."),
        "k + Geo + Pred + Spectral": (COLORS["Full"], "-"),
    }

    for ax, (split_key, title, pd_df) in zip(axes, panels):
        # Fixed-depth reference curve (k = 2..8)
        fixed = pd_df.groupby("k")["y_k"].mean().reset_index()
        fixed_sub = fixed[fixed["k"] >= 2]
        ax.plot(
            fixed_sub["k"],
            100.0 * fixed_sub["y_k"],
            marker="o",
            color="#444444",
            linewidth=1.6,
            linestyle="-",
            label="Fixed-depth baseline (k=2..8)",
            zorder=4,
        )
        for _, r in fixed_sub.iterrows():
            ax.annotate(
                f"k={int(r['k'])}",
                (r["k"], 100.0 * r["y_k"]),
                textcoords="offset points",
                xytext=(0, -12),
                ha="center",
                fontsize=8.0,
                color="#444444",
            )

        sub_c = curves_df[curves_df["eval_split"] == split_key]
        for cname, (col, ls) in style_map.items():
            cdf = sub_c[sub_c["controller"] == cname]
            if cdf.empty:
                continue
            ax.plot(
                cdf["mean_depth"],
                100.0 * cdf["accuracy"],
                color=col,
                linestyle=ls,
                linewidth=2.1,
                label=cname,
            )

        ax.set_xlabel("Average Recurrent Depth (Mean k)")
        ax.set_ylabel("End-to-End Question Accuracy (%)")
        ax.set_title(title)
        ax.legend(loc="lower right")

    _save_fig(fig, out_dir, "fig5_controller_pareto")


# ---------------------------------------------------------------------------
# Master Plot Runner
# ---------------------------------------------------------------------------

def generate_all_plots(
    gsm8k_per_depth_path: str | Path,
    gsm8k_transitions_path: str | Path,
    results_dir: str | Path,
    math500_per_depth_path: Optional[str | Path] = None,
    math500_transitions_path: Optional[str | Path] = None,
    primary_model: str = "logreg_l2",
) -> Path:
    _configure_style()
    res_dir = Path(results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    gsm_pd = pd.read_parquet(gsm8k_per_depth_path)
    gsm_tr = pd.read_parquet(gsm8k_transitions_path)
    math_pd = pd.read_parquet(math500_per_depth_path) if math500_per_depth_path else None
    math_tr = pd.read_parquet(math500_transitions_path) if math500_transitions_path else None

    plot_depth_accuracy_and_transitions(gsm_pd, gsm_tr, fig_dir, math_pd, math_tr)

    ablation_path = res_dir / "ablation_results.csv"
    if ablation_path.exists():
        ablation_df = pd.read_csv(ablation_path)
        plot_ablation_auroc(ablation_df, fig_dir, model_name=primary_model)
        for secondary in ("gbdt", "hgb"):
            if secondary in ablation_df["model"].unique() and secondary != primary_model:
                plot_ablation_auroc(ablation_df, fig_dir, model_name=secondary)

    oof_gsm_path = res_dir / "oof_gsm8k_cv_kge2.parquet"
    if oof_gsm_path.exists():
        plot_roc_pr_calibration(
            pd.read_parquet(oof_gsm_path),
            fig_dir,
            model_name=primary_model,
            split_label="GSM8K-500 (5-Fold Grouped CV, k ≥ 2)",
            stem="fig3_roc_pr_calibration_gsm8k",
        )

    oof_ood_path = res_dir / "oof_ood_gsm8k_to_math500_kge2.parquet"
    if oof_ood_path.exists():
        plot_roc_pr_calibration(
            pd.read_parquet(oof_ood_path),
            fig_dir,
            model_name=primary_model,
            split_label="OOD Transfer: GSM8K-500 → MATH-500 (k ≥ 2)",
            stem="fig3b_roc_pr_calibration_ood_math500",
        )

    coef_path = res_dir / "logreg_coefs_gsm8k_kge4.csv"
    if coef_path.exists():
        plot_feature_importance(pd.read_csv(coef_path), fig_dir)

    pareto_path = res_dir / "controller_pareto_curves.csv"
    if pareto_path.exists():
        plot_controller_pareto(pd.read_csv(pareto_path), gsm_pd, fig_dir, math_pd)

    logger.info("All figures generated in %s", fig_dir)
    return fig_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures from Phase 2/3 outputs.")
    parser.add_argument("--gsm8k-per-depth", type=str, required=True)
    parser.add_argument("--gsm8k-transitions", type=str, required=True)
    parser.add_argument("--math500-per-depth", type=str, default=None)
    parser.add_argument("--math500-transitions", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default="outputs/phase2_results")
    parser.add_argument("--model", type=str, default="logreg_l2")
    args = parser.parse_args()

    generate_all_plots(
        gsm8k_per_depth_path=args.gsm8k_per_depth,
        gsm8k_transitions_path=args.gsm8k_transitions,
        results_dir=args.results_dir,
        math500_per_depth_path=args.math500_per_depth,
        math500_transitions_path=args.math500_transitions,
        primary_model=args.model,
    )


if __name__ == "__main__":
    main()
