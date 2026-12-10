# NeurIPS 2025 Report Bundle (Overleaf-Ready)

This folder contains the complete, camera-ready LaTeX source for Group 14's ATML research report:
- `main.tex` — Complete NeurIPS-format manuscript (Abstract, Sections 1–7, TikZ Fig. 1 overview diagram, all `booktabs` result tables with exact 1,000-problem metrics, and Appendix A–B).
- `neurips_2025.sty` — Self-contained NeurIPS 2025 style file (`5.5 in × 9.0 in`, Times font, double-rule banner, `natbib`).
- `references.bib` — Verified BibTeX bibliography for all cited LoopLM, spectral, calibration, and math benchmark papers.

## How to Compile on Overleaf (2 Minutes)
1. Re-run **Step 6** of `notebooks/colab_phase2_analysis.ipynb` on Colab CPU (pulls the upgraded NeurIPS camera-ready `src/plots.py`, regenerates all PDF figures with Computer Modern math labels + `fig2b` for `k >= 4`, and runs `scripts/extract_error_cases.py`).
2. Download the `ATML_Ouro_Outputs/phase2_results/figures/` folder from your Google Drive.
3. On [Overleaf](https://www.overleaf.com/), create a new blank project and upload:
   - `report/main.tex`
   - `report/neurips_2025.sty`
   - `report/references.bib`
   - The `figures/` folder containing all `.pdf` plots (`fig1_depth_accuracy_and_transitions.pdf`, `fig2_ablation_auroc_logreg_l2.pdf`, `fig2b_ablation_auroc_kge4_logreg_l2.pdf`, `fig2b_ablation_auroc_kge4_gbdt.pdf`, `fig3_roc_pr_calibration_gsm8k.pdf`, `fig3b_roc_pr_calibration_ood_math500.pdf`, `fig4_feature_importance_kge4.pdf`, `fig5_controller_pareto.pdf`).
4. Click **Recompile** (`pdfLaTeX` compiler). Done!
