"""Qualitative failure-mode analyzer for harmful transitions (y_k=1 -> y_{k+1}=0).

Runs in seconds on CPU using saved `generations_chunk_*.jsonl` and `transitions.parquet`:
1. Categorizes every harmful transition (k >= 2) into interpretable failure modes:
   - `repetition_loop`: degenerates into repeated n-grams at depth k+1
   - `truncation_no_answer`: hit token budget without emitting a final answer delimiter
   - `format_extraction_loss`: omitted canonical delimiter (`####` / `\\boxed{}`)
   - `reasoning_divergence`: produced a clean, well-formatted *wrong* answer at depth k+1
2. Compares mean Geometric, Prediction, and Spectral features across failure modes.
3. Exports top illustrative case studies (JSON + Markdown table) for the NeurIPS paper.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd


def has_repetition_loop(text: str, ngram_n: int = 6, min_repeats: int = 3) -> bool:
    """Detect degenerate repetition loops via repeated word n-grams."""
    words = text.split()
    if len(words) < ngram_n * min_repeats:
        return False
    counts = Counter(
        tuple(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)
    )
    return counts.most_common(1)[0][1] >= min_repeats


def classify_failure_mode(
    gen_next: Dict[str, Any],
    max_tokens_thresh: int = 300,
) -> str:
    """Categorize how a previously-correct answer (y_k=1) failed at depth k+1."""
    text = str(gen_next.get("generated_text", ""))
    method = str(gen_next.get("extraction_method", "none"))
    gen_len = int(gen_next.get("gen_len", 0))

    if has_repetition_loop(text):
        return "repetition_loop"
    if gen_len >= max_tokens_thresh and method in {"none", "empty", "last_number_fallback"}:
        return "truncation_no_answer"
    if method in {"none", "empty", "last_number_fallback"}:
        return "format_extraction_loss"
    return "reasoning_divergence"


def load_generations_index(chunks_dir: Path) -> Dict[tuple[str, int], Dict[str, Any]]:
    """Index all saved generation JSONL records by (question_id, k)."""
    index: Dict[tuple[str, int], Dict[str, Any]] = {}
    for p in sorted(chunks_dir.glob("generations_chunk_*.jsonl")):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                index[(str(rec["question_id"]), int(rec["k"]))] = rec
    return index


def analyze_dataset_errors(
    dataset_dir: Path,
    output_dir: Path,
    max_tokens_thresh: int = 300,
    num_examples: int = 6,
) -> pd.DataFrame:
    """Analyze harmful transitions in `dataset_dir` and write Markdown + CSV summaries."""
    trans_path = dataset_dir / "transitions.parquet"
    chunks_dir = dataset_dir / "chunks"
    df_t = pd.read_parquet(trans_path)
    gen_idx = load_generations_index(chunks_dir)

    harmful = df_t[(df_t["y_k"] == 1) & (df_t["is_harmful"] == 1) & (df_t["k"] >= 2)].copy()
    modes: List[str] = []
    pred_next_list: List[str] = []
    text_k_list: List[str] = []
    text_next_list: List[str] = []

    for _, row in harmful.iterrows():
        qid = str(row["question_id"])
        k = int(row["k"])
        rec_k = gen_idx.get((qid, k), {})
        rec_next = gen_idx.get((qid, k + 1), {})
        modes.append(classify_failure_mode(rec_next, max_tokens_thresh=max_tokens_thresh))
        pred_next_list.append(str(rec_next.get("pred_answer", "None")))
        text_k_list.append(str(rec_k.get("generated_text", "")))
        text_next_list.append(str(rec_next.get("generated_text", "")))

    harmful["failure_mode"] = modes
    harmful["pred_answer_k_plus_1"] = pred_next_list
    harmful["text_k"] = text_k_list
    harmful["text_k_plus_1"] = text_next_list

    ds_name = str(harmful["dataset"].iloc[0]) if len(harmful) else dataset_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Summary breakdown by failure mode
    feat_cols = [
        "geo_update_norm",
        "pred_entropy",
        "pred_kl_div",
        "spec_temp_top1_energy",
        "spec_tok_eff_rank",
    ]
    summary = (
        harmful.groupby("failure_mode")
        .agg(
            count=("is_harmful", "size"),
            **{c: (c, "mean") for c in feat_cols if c in harmful.columns},
        )
        .reset_index()
        .sort_values("count", ascending=False)
    )
    summary["share_pct"] = 100.0 * summary["count"] / max(1, len(harmful))
    summary.to_csv(output_dir / f"failure_modes_{ds_name}.csv", index=False)

    # Select diverse illustrative examples (preferring k >= 4 extrapolation steps)
    extrap = harmful[harmful["k"] >= 4].copy()
    pool = extrap if len(extrap) >= num_examples else harmful
    selected = pool.sort_values("spec_tok_eff_rank", ascending=False).head(num_examples)

    md_lines = [
        f"# Qualitative Harmful-Transition Breakdown ({ds_name}, k >= 2, n={len(harmful)})\n",
        "## Failure-Mode Distribution",
        summary.to_markdown(index=False),
        "\n## Illustrative Harmful Transitions (k -> k+1)\n",
    ]
    for _, r in selected.iterrows():
        md_lines.append(
            f"### `{r['question_id']}` | Step `{int(r['k'])} -> {int(r['k'])+1}` | "
            f"Mode: `{r['failure_mode']}` | Gold: `{r['gold_answer']}` | "
            f"Pred(k): `{r['pred_answer_k']}` -> Pred(k+1): `{r['pred_answer_k_plus_1']}`"
        )
        md_lines.append(
            f"- `||Δz_k||={r['geo_update_norm']:.2f}`, `H(p_k)={r['pred_entropy']:.3f}`, "
            f"`spec_temp_top1={r['spec_temp_top1_energy']:.3f}`, `spec_tok_erank={r['spec_tok_eff_rank']:.2f}`"
        )
        md_lines.append(f"- **Depth k (correct):** `{str(r['text_k'])[-220:]}`")
        md_lines.append(f"- **Depth k+1 (wrong):** `{str(r['text_k_plus_1'])[-220:]}`\n")

    md_path = output_dir / f"failure_modes_{ds_name}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Saved {md_path} ({len(harmful)} harmful transitions analyzed)")
    print(summary.to_string(index=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract qualitative failure modes of harmful transitions.")
    parser.add_argument("--gsm8k-dir", type=str, required=True)
    parser.add_argument("--math500-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs/phase2_results")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    analyze_dataset_errors(Path(args.gsm8k_dir), out_dir, max_tokens_thresh=300)
    if args.math500_dir:
        analyze_dataset_errors(Path(args.math500_dir), out_dir, max_tokens_thresh=420)


if __name__ == "__main__":
    main()
