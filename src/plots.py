"""NeurIPS camera-ready figures for Phase 2 & Phase 3 ATML Report.

Formatted natively for NeurIPS single-column layout (5.5 in text width, Computer Modern
math typography, colorblind-safe Okabe-Ito palette, 300-DPI PNG + vector PDF):
  1. fig1_depth_accuracy_and_transitions: Accuracy vs depth k (95% Wilson CIs)
     and conditional harmful rate P(y_{k+1}=0 | y_k=1) across k -> k+1.
  2. fig2_ablation_auroc_{model}: Controlled ablation AUROC (k >= 2) on GSM8K CV & OOD.
  2b. fig2b_ablation_auroc_kge4_{model}: 3-panel unconfounded k >= 4 centerpiece
      (GSM8K CV vs MATH-500 CV vs OOD GSM8K -> MATH-500).
  3. fig3_roc_pr_calibration_gsm8k & fig3b_roc_pr_calibration_ood_math500:
     3-panel ROC, Precision-Recall, and Quantile Calibration curves.
  4. fig4_feature_importance_kge4: Human-readable standardized L2 LogReg coefficients
     with 95% question-bootstrap CIs on the unconfounded k >= 4 window.
  5. fig5_controller_pareto: Offline stopping controller Accuracy vs Mean Depth k
     Pareto frontier on GSM8K-500 (OOF) and MATH-500 (Zero-Shot OOD).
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

# Colorblind-friendly publication palette (Okabe-Ito)
COLORS = {
    "Depth": "#6E6E6E",
    "Geometric": "#0072B2",
    "Prediction": "#E69F00",
    "Spectral (Temporal)": "#D55E00",
    "Spectral (Token)": "#CC79A7",
    "Full": "#009E73",
    "Ouro Gate": "#56B4E9",
    "GSM8K": "#0072B2",
    "MATH-500": "#D55E00",
}

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "k": r"Depth $k$",
    "geo_update_norm": r"$\|\Delta z_k\|_2$ (span mean)",
    "geo_update_norm_last": r"$\|\Delta z_k\|_2$ (last tok)",
    "geo_rel_update_norm": r"Rel. norm $\|\Delta z_k\|/\|z_{k-1}\|$",
    "geo_rel_update_norm_last": r"Rel. norm (last tok)",
    "geo_state_cosine": r"$\cos(z_k, z_{k-1})$ (span)",
    "geo_state_cosine_last": r"$\cos(z_k, z_{k-1})$ (last tok)",
    "geo_update_alignment": r"$\cos(\Delta z_k, \Delta z_{k-1})$ (span)",
    "geo_update_alignment_last": r"$\cos(\Delta z_k, \Delta z_{k-1})$ (last)",
    "pred_top1_conf": r"Top-1 conf. (span)",
    "pred_top1_conf_last": r"Top-1 conf. (last tok)",
    "pred_margin": r"Top-1/2 margin (span)",
    "pred_margin_last": r"Top-1/2 margin (last)",
    "pred_entropy": r"Logit entropy $H(p_k)$",
    "pred_entropy_last": r"Logit entropy (last tok)",
    "pred_kl_div": r"$D_{\mathrm{KL}}(p_k \| p_{k-1})$ (span)",
    "pred_kl_div_last": r"$D_{\mathrm{KL}}(p_k \| p_{k-1})$ (last)",
    "pred_argmax_flip": r"Argmax flip rate (span)",
    "pred_argmax_flip_last": r"Argmax flip (last tok)",
    "spec_temp_entropy": r"Temporal $H_{\mathrm{spec}}$ (span)",
    "spec_temp_eff_rank": r"Temporal eff. rank (span)",
    "spec_temp_top1_energy": r"Temporal top-1 energy (span)",
    "spec_temp_last_entropy": r"Temporal $H_{\mathrm{spec}}$ (last tok)",
    "spec_temp_last_eff_rank": r"Temporal eff. rank (last)",
    "spec_temp_last_top1_energy": r"Temporal top-1 energy (last)",
    "spec_tok_entropy": r"Token $H_{\mathrm{spec}}$ ($m{=}16$)",
    "spec_tok_eff_rank": r"Token eff. rank ($m{=}16$)",
    "spec_tok_top1_energy": r"Token top-1 energy ($m{=}16$)",
    "ouro_gate_logit_k": r"Ouro exit-gate logit",
}


def _configure_style() -> None:
    """Configure NeurIPS-matched Computer Modern math & clean serif typography."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "legend.fontsize": 7.8,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.tight_layout(pad=0.7)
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
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))

    # Panel A: Accuracy vs Recurrent Depth k
    ax = axes[0]
    datasets = [("GSM8K", gsm_per_depth, COLORS["GSM8K"], "o")]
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
            markersize=4.8,
            color=color,
            linewidth=1.8,
            capsize=2.8,
            elinewidth=1.0,
            label=f"{label} ($n={df_d['question_id'].nunique()}$)",
        )

    ax.axvline(4, color="#555555", linestyle=":", linewidth=1.2, label=r"Trained depth ($k=4$)")
    ax.set_xlabel(r"Recurrent Depth $k$")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_title(r"(a) Accuracy vs. Recurrent Depth $k$")
    ax.set_xticks(range(1, 9))
    ax.legend(loc="lower right")

    # Panel B: Harmful transition rate P(y_{k+1}=0 | y_k=1) across k -> k+1
    ax = axes[1]
    t_datasets = [("GSM8K", gsm_transitions, COLORS["GSM8K"])]
    if math_transitions is not None:
        t_datasets.append(("MATH-500", math_transitions, COLORS["MATH-500"]))

    steps = sorted(gsm_transitions["k"].unique())
    x = np.arange(len(steps))
    width = 0.36 if len(t_datasets) == 2 else 0.55

    max_hi = 0.0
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
            max_hi = max(max_hi, 100.0 * hi)
        offset = (idx - 0.5 * (len(t_datasets) - 1)) * width
        ax.bar(
            x + offset,
            rates,
            width=width,
            color=color,
            alpha=0.88,
            yerr=[lo_e, hi_e],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
            label=label,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([rf"${int(k)}\!\to\!{int(k)+1}$" for k in steps])
    ax.set_xlabel(r"Recurrent Transition ($k \to k+1$)")
    ax.set_ylabel(r"Harmful Rate $P(y_{k+1}=0 \mid y_k=1)$ (%)")
    ax.set_title("(b) Harmful Update Rate by Transition")
    ax.set_ylim(0, min(60.0, max_hi * 1.18 + 2.0))
    ax.legend(loc="upper left")

    _save_fig(fig, out_dir, "fig1_depth_accuracy_and_transitions")


# ---------------------------------------------------------------------------
# Figure 2 & 2b: Controlled Ablation AUROC Comparison (k >= 2 and k >= 4)
# ---------------------------------------------------------------------------

def _plot_ablation_panels(
    ablation_df: pd.DataFrame,
    splits: List[Tuple[str, str]],
    out_dir: Path,
    stem: str,
    model_name: str = "logreg_l2",
) -> None:
    fset_order = [
        ("depth_only", r"Depth $k$ only", COLORS["Depth"]),
        ("k_plus_ouro_gate", r"$k$ + Ouro Exit Gate", COLORS["Ouro Gate"]),
        ("k_plus_geo", r"$k$ + Geometric", COLORS["Geometric"]),
        ("k_plus_pred", r"$k$ + Prediction", COLORS["Prediction"]),
        ("k_plus_geo_pred", r"$k$ + Geo + Pred (Base)", "#2C5AA0"),
        ("k_plus_spec_temp", r"$k$ + Spectral (Temp.)", COLORS["Spectral (Temporal)"]),
        ("k_plus_spec_tok", r"$k$ + Spectral (Tok.)", COLORS["Spectral (Token)"]),
        ("k_plus_spec", r"$k$ + Spectral (All)", "#B22222"),
        ("k_plus_geo_pred_spec", r"$k$ + Geo + Pred + Spec", COLORS["Full"]),
    ]

    available_splits = [
        (s, title)
        for s, title in splits
        if ((ablation_df["eval_split"] == s) & (ablation_df["model"] == model_name)).any()
    ]
    if not available_splits:
        return

    n_panels = len(available_splits)
    fig_w = 4.4 * n_panels if n_panels <= 2 else 3.15 * n_panels
    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, 3.65), sharey=True)
    if n_panels == 1:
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
        ax.barh(y_pos, vals, color=cols, alpha=0.88, height=0.64)
        ax.errorbar(vals, y_pos, xerr=[lo_e, hi_e], fmt="none", ecolor="#222222", capsize=2.3, linewidth=1.0)
        ax.axvline(0.5, color="#888888", linestyle="--", linewidth=0.9)
        if "k_plus_geo_pred" in sub.index:
            ax.axvline(float(sub.loc["k_plus_geo_pred", "auroc"]), color="#2C5AA0", linestyle=":", linewidth=1.1)

        max_x = max(v + h for v, h in zip(vals, hi_e))
        for yi, v in enumerate(vals):
            ax.text(v + hi_e[yi] + 0.007, yi, f"{v:.3f}", va="center", fontsize=8.4)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlabel("AUROC (95% Question-Bootstrap CI)", fontsize=8.8)
        ax.set_title(title, fontsize=9.6)
        ax.set_xlim(0.42, min(0.95, max(0.68, max_x + 0.070)))

    _save_fig(fig, out_dir, stem)


def plot_ablation_auroc(
    ablation_df: pd.DataFrame,
    out_dir: Path,
    model_name: str = "logreg_l2",
) -> None:
    _plot_ablation_panels(
        ablation_df,
        splits=[
            ("gsm8k_cv_k>=2", r"GSM8K-500 CV ($k \geq 2$)"),
            ("math500_cv_k>=2", r"MATH-500 CV ($k \geq 2$)"),
            ("ood_gsm8k_to_math500_k>=2", r"OOD: GSM8K $\to$ MATH ($k \geq 2$)"),
        ],
        out_dir=out_dir,
        stem=f"fig2_ablation_auroc_{model_name}",
        model_name=model_name,
    )
    _plot_ablation_panels(
        ablation_df,
        splits=[
            ("gsm8k_cv_k>=4", r"GSM8K-500 CV ($k \geq 4$, $w=4$)"),
            ("math500_cv_k>=4", r"MATH-500 CV ($k \geq 4$, $w=4$)"),
            ("ood_gsm8k_to_math500_k>=4", r"OOD: GSM8K $\to$ MATH ($k \geq 4$)"),
        ],
        out_dir=out_dir,
        stem=f"fig2b_ablation_auroc_kge4_{model_name}",
        model_name=model_name,
    )


# ---------------------------------------------------------------------------
# Figure 3: ROC, Precision-Recall, and Calibration Reliability Diagram
# ---------------------------------------------------------------------------

def plot_roc_pr_calibration(
    oof_df: pd.DataFrame,
    out_dir: Path,
    model_name: str = "logreg_l2",
    split_label: str = r"GSM8K-500 (5-Fold Grouped CV, $k \geq 2$)",
    stem: str = "fig3_roc_pr_calibration",
) -> None:
    specs = [
        ("depth_only", r"Depth $k$ only", COLORS["Depth"], ":"),
        ("k_plus_geo_pred", r"$k$ + Geo + Pred", COLORS["Geometric"], "--"),
        ("k_plus_spec", r"$k$ + Spectral", COLORS["Spectral (Temporal)"], "-."),
        ("k_plus_geo_pred_spec", r"$k$ + Geo + Pred + Spec", COLORS["Full"], "-"),
    ]
    y = oof_df["is_harmful"].to_numpy(dtype=int)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1))
    ax_roc, ax_pr, ax_cal = axes

    max_obs_cal = 0.22
    for fkey, label, color, ls in specs:
        col = f"prob__{model_name}__{fkey}"
        if col not in oof_df.columns:
            continue
        p = oof_df[col].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=1.7, label=f"{label} ({auc:.3f})")

        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=1.7, label=f"{label} ({ap:.3f})")

        # Calibration curve (8 quantile bins)
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, 9)))
        if len(edges) >= 3:
            mean_p, emp_y = [], []
            for i in range(len(edges) - 1):
                lo, hi = edges[i], edges[i + 1]
                mask = (p >= lo) & (p <= hi) if i == len(edges) - 2 else (p >= lo) & (p < hi)
                if mask.sum() >= 5:
                    mp = float(p[mask].mean())
                    ey = float(y[mask].mean())
                    mean_p.append(mp)
                    emp_y.append(ey)
                    max_obs_cal = max(max_obs_cal, mp, ey)
            if mean_p:
                ax_cal.plot(
                    mean_p, emp_y, marker="o", color=color, linestyle=ls,
                    linewidth=1.5, markersize=3.8, label=label,
                )

    ax_roc.plot([0, 1], [0, 1], color="#AAAAAA", linestyle="--", linewidth=0.9)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("(a) ROC Curve")
    ax_roc.legend(loc="lower right", fontsize=7.2)

    ax_pr.axhline(y.mean(), color="#AAAAAA", linestyle="--", linewidth=0.9, label=f"Prevalence ({y.mean():.3f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("(b) Precision-Recall Curve")
    ax_pr.legend(loc="upper right", fontsize=7.2)

    cal_lim = min(0.50, max_obs_cal * 1.15)
    ax_cal.plot([0, cal_lim], [0, cal_lim], color="#888888", linestyle="--", linewidth=0.9, label="Perfect calibration")
    ax_cal.set_xlim(0.0, cal_lim)
    ax_cal.set_ylim(0.0, cal_lim)
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Harmful Frequency")
    ax_cal.set_title("(c) Calibration (Quantile Bins)")
    ax_cal.legend(loc="lower right", fontsize=7.2)

    fig.suptitle(split_label, y=1.03, fontsize=10.5, fontweight="bold")
    _save_fig(fig, out_dir, stem)


# ---------------------------------------------------------------------------
# Figure 4: Standardized Logistic Regression Coefficients (k >= 4 Unconfounded)
# ---------------------------------------------------------------------------

def plot_feature_importance(coef_df: pd.DataFrame, out_dir: Path, top_n: int = 12) -> None:
    sub = coef_df.head(top_n).copy()
    fig, ax = plt.subplots(figsize=(6.8, 4.1))

    y_pos = np.arange(len(sub))
    vals = sub["coef"].to_numpy(dtype=float)
    lo_e = np.maximum(0.0, vals - sub["ci_lo"].to_numpy(dtype=float))
    hi_e = np.maximum(0.0, sub["ci_hi"].to_numpy(dtype=float) - vals)
    cols = [COLORS.get(g, "#666666") for g in sub["group"]]
    pretty_labels = [FEATURE_DISPLAY_NAMES.get(f, f) for f in sub["feature"]]

    ax.barh(y_pos, vals, color=cols, alpha=0.88, height=0.64)
    ax.errorbar(vals, y_pos, xerr=[lo_e, hi_e], fmt="none", ecolor="#222222", capsize=2.5, linewidth=1.0)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(pretty_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Log-Odds Coefficient (95% Question-Bootstrap CI)")
    ax.set_title(r"Top Standardized Predictors of Harmful Updates (GSM8K, $k \geq 4$)")

    handles = []
    seen = set()
    for g in sub["group"]:
        if g not in seen:
            seen.add(g)
            handles.append(plt.Rectangle((0, 0), 1, 1, color=COLORS.get(g, "#666666"), label=g))
    ax.legend(handles=handles, loc="lower right", title="Feature Group", title_fontsize=8.0)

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
        panels.append(("math500_ood", r"MATH-500 (Zero-Shot OOD from GSM8K)", math_per_depth))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 3.7))
    if len(panels) == 1:
        axes = [axes]

    style_map = {
        "Ouro Exit Gate": (COLORS["Ouro Gate"], ":"),
        "k + Geo + Pred": (COLORS["Geometric"], "--"),
        "k + Spectral": (COLORS["Spectral (Temporal)"], "-."),
        "k + Geo + Pred + Spectral": (COLORS["Full"], "-"),
    }

    for ax, (split_key, title, pd_df) in zip(axes, panels):
        fixed = pd_df.groupby("k")["y_k"].mean().reset_index()
        fixed_sub = fixed[fixed["k"] >= 2]
        ax.plot(
            fixed_sub["k"],
            100.0 * fixed_sub["y_k"],
            marker="o",
            markersize=4.5,
            color="#333333",
            linewidth=1.5,
            linestyle="-",
            label=r"Fixed depth ($k=2\dots 8$)",
            zorder=4,
        )
        k_offsets = {
            2: (-6, -12),
            3: (0, 8),
            4: (7, 8),
            5: (-7, -12),
            6: (7, 8),
            7: (4, 8),
            8: (0, 8),
        }
        for _, r in fixed_sub.iterrows():
            k_int = int(r["k"])
            dx, dy = k_offsets.get(k_int, (0, 8))
            ax.annotate(
                rf"$k={k_int}$",
                (r["k"], 100.0 * r["y_k"]),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="center",
                fontsize=7.8,
                color="#333333",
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
                linewidth=1.8,
                label=cname,
            )

        ax.set_xlabel(r"Average Recurrent Depth (Mean $k$)")
        ax.set_ylabel("End-to-End Question Accuracy (%)")
        ax.set_title(title)
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo - 0.8, y_hi + 0.8)
        ax.legend(loc="lower left" if split_key == "gsm8k_oof" else "lower left", fontsize=7.4)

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
            split_label=r"GSM8K-500 (5-Fold Grouped CV, $k \geq 2$)",
            stem="fig3_roc_pr_calibration_gsm8k",
        )

    oof_ood_path = res_dir / "oof_ood_gsm8k_to_math500_kge2.parquet"
    if oof_ood_path.exists():
        plot_roc_pr_calibration(
            pd.read_parquet(oof_ood_path),
            fig_dir,
            model_name=primary_model,
            split_label=r"OOD Transfer: GSM8K-500 $\to$ MATH-500 ($k \geq 2$)",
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
    parser = argparse.ArgumentParser(description="Generate NeurIPS publication figures from Phase 2/3 outputs.")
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
