"""Local end-to-end tests for Phase 2 (train_eval.py) and Phase 3 (controller.py, plots.py)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, roc_auc_score

from src.controller import run_controller_experiments
from src.features import ALL_FEATURE_COLUMNS
from src.plots import generate_all_plots
from src.run_inference import build_transitions_dataframe
from src.train_eval import (
    SPECTRAL_CORE,
    _fast_auprc,
    _fast_auroc,
    compute_ece,
    get_feature_sets,
    paired_question_bootstrap_test,
    run_full_evaluation,
)


def _make_synthetic_dataset(
    dataset_name: str,
    n_questions: int = 80,
    seed: int = 42,
    spectral_signal_strength: float = 1.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic per-depth and transition tables with known spectral signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for qi in range(n_questions):
        qid = f"{dataset_name}_test_{qi:04d}"
        # Create depth correctness trajectory peaking around k=4 then occasionally failing
        y_seq = [int(rng.random() < 0.25)]
        for k in range(2, 9):
            prev = y_seq[-1]
            if prev == 0:
                y_seq.append(int(rng.random() < (0.65 if k <= 4 else 0.15)))
            else:
                fail_prob = 0.06 if k <= 4 else 0.18
                y_seq.append(int(rng.random() >= fail_prob))

        for k in range(1, 9):
            is_next_harmful = (k < 8) and (y_seq[k - 1] == 1) and (y_seq[k] == 0)
            row = {
                "question_id": qid,
                "dataset": dataset_name,
                "k": k,
                "y_k": y_seq[k - 1],
                "ouro_gate_logit_k": float(rng.normal(0.0, 1.0)),
            }
            for col in ALL_FEATURE_COLUMNS:
                val = float(rng.normal(0.0, 1.0))
                if col == "spec_temp_window_len":
                    val = float(min(4, k))
                elif col == "spec_tok_window_len":
                    val = 16.0
                elif col.startswith("geo_") and is_next_harmful:
                    val += 0.35
                elif col in {"spec_temp_eff_rank", "spec_tok_eff_rank"} and is_next_harmful:
                    val += spectral_signal_strength
                elif col == "spec_temp_top1_energy" and is_next_harmful:
                    val -= spectral_signal_strength
                if k == 1 and col in {
                    "geo_update_alignment",
                    "geo_update_alignment_last",
                    "pred_kl_div",
                    "pred_kl_div_last",
                    "pred_argmax_flip",
                    "pred_argmax_flip_last",
                }:
                    val = float("nan")
                row[col] = val
            rows.append(row)

    per_depth_df = pd.DataFrame(rows)
    transitions_df = build_transitions_dataframe(per_depth_df)
    return per_depth_df, transitions_df


class TestPhase2And3(unittest.TestCase):
    def test_spectral_feature_sets_exclude_window_length(self):
        fsets = get_feature_sets()
        for name, cols in fsets.items():
            self.assertNotIn("spec_temp_window_len", cols, f"{name} must not leak k via spec_temp_window_len")
            self.assertNotIn("spec_tok_window_len", cols, f"{name} must not leak k via spec_tok_window_len")
        self.assertEqual(len(SPECTRAL_CORE), 9)

    def test_fast_metrics_match_sklearn_with_ties(self):
        rng = np.random.default_rng(123)
        y = (rng.random(200) < 0.25).astype(int)
        # Deliberately include ties (discrete grid)
        scores = np.round(rng.random(200), 1)
        self.assertAlmostEqual(_fast_auroc(y, scores), roc_auc_score(y, scores), places=10)
        self.assertAlmostEqual(_fast_auprc(y, scores), average_precision_score(y, scores), places=10)

    def test_ece_perfect_vs_miscalibrated(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        p_perf = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        p_bad = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(compute_ece(y, p_perf), 0.0, places=6)
        self.assertAlmostEqual(compute_ece(y, p_bad), 1.0, places=6)

    def test_paired_bootstrap_detects_clear_improvement(self):
        rng = np.random.default_rng(7)
        qids = np.repeat(np.arange(100), 4)
        y = (rng.random(400) < 0.2).astype(int)
        p_base = np.clip(0.2 + 0.1 * rng.normal(size=400), 0.01, 0.99)
        p_full = np.clip(0.15 + 0.5 * y + 0.1 * rng.normal(size=400), 0.01, 0.99)
        res = paired_question_bootstrap_test(y, p_full, p_base, qids, n_boot=300, seed=42)
        self.assertGreater(res["delta_auroc"], 0.25)
        self.assertLess(res["p_one_sided_auroc"], 0.01)

    def test_full_phase2_and_phase3_pipeline_end_to_end(self):
        gsm_pd, gsm_tr = _make_synthetic_dataset("gsm8k", n_questions=80, seed=11, spectral_signal_strength=1.4)
        math_pd, math_tr = _make_synthetic_dataset("math500", n_questions=60, seed=22, spectral_signal_strength=1.4)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            gsm_pd_p = tmp_dir / "gsm_pd.parquet"
            gsm_tr_p = tmp_dir / "gsm_tr.parquet"
            math_pd_p = tmp_dir / "math_pd.parquet"
            math_tr_p = tmp_dir / "math_tr.parquet"
            out_dir = tmp_dir / "phase2_out"

            gsm_pd.to_parquet(gsm_pd_p, index=False)
            gsm_tr.to_parquet(gsm_tr_p, index=False)
            math_pd.to_parquet(math_pd_p, index=False)
            math_tr.to_parquet(math_tr_p, index=False)

            res = run_full_evaluation(
                gsm8k_transitions_path=gsm_tr_p,
                math500_transitions_path=math_tr_p,
                output_dir=out_dir,
                models=("logreg_l2", "gbdt"),
                n_splits=5,
                n_boot=200,
                seed=42,
            )

            # Verify synthetic spectral signal clearly beats k+Geo+Pred
            bt = res["boot_df"]
            gsm_bt = bt[
                (bt["eval_split"] == "gsm8k_cv_k>=2")
                & (bt["model"] == "logreg_l2")
                & (bt["comparison"] == "Add Spectral to (k+Geo+Pred)")
            ].iloc[0]
            self.assertGreater(gsm_bt["delta_auroc"], 0.05)

            # Verify OOD transfer ran and saved outputs
            self.assertTrue((out_dir / "ablation_results.csv").exists())
            self.assertTrue((out_dir / "bootstrap_significance.csv").exists())
            self.assertTrue((out_dir / "phase2_report.md").exists())
            self.assertTrue((out_dir / "oof_ood_gsm8k_to_math500_kge2.parquet").exists())

            # Run Phase 3 offline stopping controller
            ctrl_summary = run_controller_experiments(
                gsm8k_per_depth_path=gsm_pd_p,
                gsm8k_transitions_path=gsm_tr_p,
                math500_per_depth_path=math_pd_p,
                math500_transitions_path=math_tr_p,
                output_dir=out_dir,
                k_min=3,
                model_name="logreg_l2",
                n_splits=5,
                seed=42,
            )
            self.assertIn("gsm8k_oof", ctrl_summary)
            self.assertIn("math500_ood", ctrl_summary)
            self.assertTrue((out_dir / "controller_pareto_curves.csv").exists())

            # Generate all publication figures
            fig_dir = generate_all_plots(
                gsm8k_per_depth_path=gsm_pd_p,
                gsm8k_transitions_path=gsm_tr_p,
                results_dir=out_dir,
                math500_per_depth_path=math_pd_p,
                math500_transitions_path=math_tr_p,
                primary_model="logreg_l2",
            )
            pngs = list(fig_dir.glob("*.png"))
            pdfs = list(fig_dir.glob("*.pdf"))
            self.assertGreaterEqual(len(pngs), 5)
            self.assertEqual(len(pngs), len(pdfs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
