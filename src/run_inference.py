"""Batched inference, inline feature extraction, Drive checkpointing, and transition summary.

Pipeline per chunk (default: 50 questions, resumable):
  For each depth k in depths (default k = 1..8):
    1. Set Ouro recurrent depth to k (with early_exit_threshold=1.0).
    2. Run left-padded batched greedy generation on the chunk.
    3. Truncate each completion at stop strings and grade against gold answer -> y_k.
    4. Re-left-pad [prompt, gen_content_k] and run ONE no-cache depth-k forward pass
       to extract z_0..z_k and (p_{k-1}, p_k) over the last m=16 content-predicting tokens.
    5. Compute Geometric, Prediction, and Spectral scalar features inline and discard tensors.
  After all depths k=1..8 finish for the chunk:
    - Checkpoint per_depth_chunk_XXXX.parquet, transitions_chunk_XXXX.parquet,
      and generations_chunk_XXXX.jsonl to output_dir (e.g., Google Drive).

After all chunks complete:
  - Merge into `per_depth.parquet` and `transitions.parquet` with exact schema:
      (question_id, dataset, k, y_k, y_k_plus_1, is_harmful, <features>, ...)
  - Print & save accuracy-by-depth and harmful-vs-safe transition summary tables.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Mitigate CUDA allocator fragmentation from UniversalTransformerCache torch.cat growth
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Allow running directly as `python src/run_inference.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from src.features import ALL_FEATURE_COLUMNS, extract_all_features
from src.grading import grade_answer
from src.model_hooks import (
    OuroArchitectureInfo,
    extract_step_states_and_logits,
    load_ouro_model,
    set_recurrent_depth,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standard 4-Shot GSM8K CoT Exemplars (clean `#### <answer>` format for base LMs)
# ---------------------------------------------------------------------------

GSM8K_FEW_SHOT_EXEMPLARS: List[Tuple[str, str]] = [
    (
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6.\n#### 6",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5.\n#### 5",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. "
        "After eating 35, they had 74 - 35 = 39.\n#### 39",
    ),
    (
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
        "How many lollipops did Jason give to Denny?",
        "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. "
        "So he gave Denny 20 - 12 = 8.\n#### 8",
    ),
]

# Concise 4-Shot MATH-500 CoT Exemplars (clean `\boxed{...}` format for base LMs)
MATH500_FEW_SHOT_EXEMPLARS: List[Tuple[str, str]] = [
    (
        "Find the value of $x$ such that $3x + 7 = 22$.",
        "Subtract $7$ from both sides to get $3x = 15$. Dividing by $3$ gives $x = 5$.\n"
        "The final answer is $\\boxed{5}$.",
    ),
    (
        "Simplify $\\frac{3}{4} + \\frac{5}{6}$ as a common fraction.",
        "The least common denominator of $4$ and $6$ is $12$. "
        "We have $\\frac{3}{4} + \\frac{5}{6} = \\frac{9}{12} + \\frac{10}{12} = \\frac{19}{12}$.\n"
        "The final answer is $\\boxed{\\frac{19}{12}}$.",
    ),
    (
        "What is the area of a right triangle with legs of length $6$ and $8$?",
        "The area of a right triangle is $\\frac{1}{2} \\times \\text{base} \\times \\text{height} = \\frac{1}{2} \\times 6 \\times 8 = 24$.\n"
        "The final answer is $\\boxed{24}$.",
    ),
    (
        "If $f(x) = 2x^2 - 3$, what is $f(4)$?",
        "Substituting $x = 4$, we get $f(4) = 2(4^2) - 3 = 2(16) - 3 = 32 - 3 = 29$.\n"
        "The final answer is $\\boxed{29}$.",
    ),
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_questions(cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    """Load dataset questions from Hugging Face `datasets`."""
    from datasets import load_dataset

    ds_cfg = cfg["dataset"]
    ds_name = ds_cfg["name"].lower().strip()
    hf_path = ds_cfg["hf_path"]
    hf_config = ds_cfg.get("hf_config")
    split = ds_cfg.get("split", "test")
    start_idx = int(ds_cfg.get("start_index", 0))
    num_q = ds_cfg.get("num_questions")

    logger.info("Loading dataset %s (%s, split=%s)...", hf_path, hf_config, split)
    ds = load_dataset(hf_path, hf_config, split=split) if hf_config else load_dataset(hf_path, split=split)

    end_idx = len(ds) if num_q is None else min(len(ds), start_idx + int(num_q))
    questions: List[Dict[str, str]] = []
    for idx in range(start_idx, end_idx):
        row = ds[idx]
        if ds_name == "gsm8k":
            q_text = row["question"]
            gold = row["answer"]
        elif ds_name in {"math500", "math-500", "math"}:
            q_text = row.get("problem") or row["question"]
            gold = row.get("answer") or row["solution"]
        else:
            raise ValueError(f"Unsupported dataset: {ds_name!r}")

        questions.append(
            {
                "question_id": f"{ds_name}_{split}_{idx:04d}",
                "dataset": ds_name,
                "question": q_text,
                "gold_answer": gold,
            }
        )

    logger.info("Loaded %d questions (%s .. %s).", len(questions), questions[0]["question_id"], questions[-1]["question_id"])
    return questions


def build_prompt(
    question: str,
    dataset: str,
    tokenizer: Any,
    prompt_mode: str = "few_shot",
    num_few_shot: int = 4,
) -> str:
    """Format a math question into either a few-shot CoT prompt or chat-template prompt."""
    ds = dataset.lower().strip()

    if prompt_mode == "chat" and getattr(tokenizer, "chat_template", None):
        if ds == "gsm8k":
            instruction = (
                "Solve the following math problem step by step. "
                "Finish with the final numeric answer on a new line in the format `#### <number>`.\n\n"
                f"Question: {question}"
            )
        else:
            instruction = (
                "Solve the following math problem step by step and put your final answer in \\boxed{}.\n\n"
                f"Problem: {question}"
            )
        messages = [{"role": "user", "content": instruction}]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    # Default: clean few-shot CoT prompt (works reliably for base ByteDance/Ouro-1.4B)
    if ds == "gsm8k":
        exemplars = GSM8K_FEW_SHOT_EXEMPLARS[: max(0, int(num_few_shot))]
        blocks = [f"Question: {q}\nAnswer: {a}" for q, a in exemplars]
        blocks.append(f"Question: {question}\nAnswer:")
        return "\n\n".join(blocks)

    exemplars = MATH500_FEW_SHOT_EXEMPLARS[: max(0, int(num_few_shot))]
    if exemplars:
        blocks = [f"Problem: {p}\nSolution: {s}" for p, s in exemplars]
        blocks.append(f"Problem: {question}\nSolution:")
        return "\n\n".join(blocks)

    return (
        "Solve the following math problem step by step and put your final answer inside \\boxed{}.\n\n"
        f"Problem: {question}\nSolution:"
    )


def truncate_at_stop_strings(text: str, stop_strings: Sequence[str]) -> str:
    """Truncate generated completion at the earliest occurrence of any stop string."""
    earliest = len(text)
    for s in stop_strings:
        if not s:
            continue
        pos = text.find(s)
        if pos != -1 and pos < earliest:
            earliest = pos
    return text[:earliest].rstrip()


def _left_pad_token_lists(
    token_lists: Sequence[List[int]],
    pad_token_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Left-pad a batch of token ID lists and return (input_ids, attention_mask, pad_lens)."""
    max_len = max(len(seq) for seq in token_lists)
    batch_ids: List[List[int]] = []
    batch_mask: List[List[int]] = []
    pad_lens: List[int] = []
    for seq in token_lists:
        pad_n = max_len - len(seq)
        pad_lens.append(pad_n)
        batch_ids.append([pad_token_id] * pad_n + seq)
        batch_mask.append([0] * pad_n + [1] * len(seq))
    return (
        torch.tensor(batch_ids, dtype=torch.long, device=device),
        torch.tensor(batch_mask, dtype=torch.long, device=device),
        pad_lens,
    )


def _generate_batch(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    do_sample: bool,
    stop_strings: Sequence[str],
) -> Tuple[List[List[int]], List[str]]:
    """Run left-padded batched greedy generation and return (prompt_token_lists, truncated_texts)."""
    tokenizer.padding_side = "left"
    enc = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
    )
    device = next(model.parameters()).device
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    padded_prompt_len = input_ids.shape[1]

    gen_kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if not do_sample:
        # Clear sampling params to prevent transformers warnings on greedy decoding
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None

    with torch.inference_mode():
        try:
            if stop_strings:
                gen_out = model.generate(
                    **gen_kwargs,
                    stop_strings=list(stop_strings),
                    tokenizer=tokenizer,
                )
            else:
                gen_out = model.generate(**gen_kwargs)
        except TypeError:
            # Fallback if custom Ouro generate wrapper doesn't accept stop_strings
            gen_out = model.generate(**gen_kwargs)

    prompt_token_lists: List[List[int]] = []
    truncated_texts: List[str] = []

    for b in range(len(prompts)):
        # Recover unpadded prompt tokens
        p_mask = attention_mask[b].bool()
        p_tokens = input_ids[b][p_mask].tolist()
        prompt_token_lists.append(p_tokens)

        gen_tokens = gen_out[b, padded_prompt_len:]
        raw_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        trunc_text = truncate_at_stop_strings(raw_text, stop_strings)
        truncated_texts.append(trunc_text)

    del input_ids, attention_mask, gen_out
    return prompt_token_lists, truncated_texts


def resolve_batch_size_for_depth(
    k: int,
    base_batch_size: int,
    high_depth_k_threshold: int = 6,
    high_depth_batch_size: Optional[int] = None,
) -> int:
    """Select VRAM-safe batch size for depth k (avoids KV-cache fragmentation at high k)."""
    if k >= high_depth_k_threshold:
        if high_depth_batch_size is not None:
            return max(1, min(int(base_batch_size), int(high_depth_batch_size)))
        return max(1, int(base_batch_size) // 2)
    return max(1, int(base_batch_size))


def run_chunk(
    model: torch.nn.Module,
    tokenizer: Any,
    arch_info: OuroArchitectureInfo,
    chunk_questions: Sequence[Dict[str, str]],
    cfg: Dict[str, Any],
    chunk_idx: int = 0,
    chunks_dir: Optional[Path] = None,
    resume: bool = True,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Run all depths k in cfg['inference']['depths'] on a chunk of questions.

    If `chunks_dir` is provided, each depth k is checkpointed immediately to
    `chunk_{chunk_idx:04d}_k{k}.parquet` so disconnects mid-chunk never lose
    completed depths.
    """
    inf_cfg = cfg["inference"]
    feat_cfg = cfg["features"]
    prompt_cfg = cfg["prompting"]
    model_cfg = cfg["model"]

    depths: List[int] = [int(k) for k in inf_cfg["depths"]]
    base_batch_size: int = int(inf_cfg["batch_size"])
    base_ext_batch_size: int = int(inf_cfg.get("extraction_batch_size", base_batch_size))
    high_k_thresh: int = int(inf_cfg.get("high_depth_k_threshold", 6))
    high_k_bs: Optional[int] = inf_cfg.get("high_depth_batch_size")
    max_new_tokens: int = int(inf_cfg["max_new_tokens"])
    do_sample: bool = bool(inf_cfg.get("do_sample", False))
    disable_early_exit: bool = bool(model_cfg.get("disable_early_exit", True))

    w_temp: int = int(feat_cfg["temporal_window_w"])
    m_tok: int = int(feat_cfg["token_window_m"])
    eps: float = float(feat_cfg.get("eps", 1e-8))

    prompt_mode: str = prompt_cfg.get("mode", "few_shot")
    num_few_shot: int = int(prompt_cfg.get("num_few_shot", 4))
    stop_strings: List[str] = list(prompt_cfg.get("stop_strings", []))
    save_jsonl: bool = bool(cfg.get("checkpointing", {}).get("save_generations_jsonl", True))

    prompts = [
        build_prompt(
            q["question"],
            dataset=q["dataset"],
            tokenizer=tokenizer,
            prompt_mode=prompt_mode,
            num_few_shot=num_few_shot,
        )
        for q in chunk_questions
    ]

    device = next(model.parameters()).device
    per_depth_dfs: List[pd.DataFrame] = []
    generation_logs: List[Dict[str, Any]] = []

    for k in depths:
        depth_pq = (
            chunks_dir / f"chunk_{chunk_idx:04d}_k{k}.parquet"
            if chunks_dir is not None
            else None
        )
        depth_jl = (
            chunks_dir / f"chunk_{chunk_idx:04d}_k{k}.jsonl"
            if chunks_dir is not None
            else None
        )

        if resume and depth_pq is not None and depth_pq.exists():
            cached_df = pd.read_parquet(depth_pq)
            if len(cached_df) == len(chunk_questions):
                logger.info("  Depth k=%d already checkpointed at %s; resuming.", k, depth_pq)
                per_depth_dfs.append(cached_df)
                if depth_jl is not None and depth_jl.exists():
                    with open(depth_jl, "r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                generation_logs.append(json.loads(line))
                continue

        t0 = time.time()
        batch_size = resolve_batch_size_for_depth(k, base_batch_size, high_k_thresh, high_k_bs)
        ext_batch_size = resolve_batch_size_for_depth(k, base_ext_batch_size, high_k_thresh, high_k_bs)

        set_recurrent_depth(
            model,
            k=k,
            disable_early_exit=disable_early_exit,
            arch_info=arch_info,
        )

        # Step 1: Batched greedy generation at depth k
        all_prompt_toks: List[List[int]] = []
        all_gen_texts: List[str] = []
        for start in range(0, len(chunk_questions), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            p_toks, g_texts = _generate_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=batch_prompts,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                stop_strings=stop_strings,
            )
            all_prompt_toks.extend(p_toks)
            all_gen_texts.extend(g_texts)
            if k >= 5 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Step 2: Grade generations & prepare full [prompt, gen_content] sequences
        grades = []
        full_token_seqs: List[List[int]] = []
        gen_token_lens: List[int] = []
        for q, p_toks, g_text in zip(chunk_questions, all_prompt_toks, all_gen_texts):
            grade = grade_answer(q["dataset"], g_text, q["gold_answer"])
            grades.append(grade)
            g_toks = tokenizer.encode(g_text, add_special_tokens=False)
            gen_token_lens.append(len(g_toks))
            full_token_seqs.append(p_toks + g_toks)

        # Step 3: Batched no-cache forward pass at depth k & inline scalar feature extraction
        depth_rows: List[Dict[str, Any]] = []
        depth_gen_logs: List[Dict[str, Any]] = []
        for start in range(0, len(chunk_questions), ext_batch_size):
            end = min(len(chunk_questions), start + ext_batch_size)
            sub_seqs = full_token_seqs[start:end]
            ext_ids, ext_mask, pad_lens = _left_pad_token_lists(
                sub_seqs,
                pad_token_id=tokenizer.pad_token_id,
                device=device,
            )
            seq_total_len = ext_ids.shape[1]

            span_slices: List[Tuple[int, int]] = []
            for pad_n in pad_lens:
                valid_len = seq_total_len - pad_n
                s_end = seq_total_len - 1 if valid_len >= 2 else seq_total_len
                s_start = max(pad_n, s_end - m_tok)
                span_slices.append((s_start, s_end))

            extracted_batch = extract_step_states_and_logits(
                model=model,
                input_ids=ext_ids,
                attention_mask=ext_mask,
                depth_k=k,
                span_slices=span_slices,
                token_window_m=m_tok,
                return_all_logits=False,
                disable_early_exit=disable_early_exit,
                arch_info=arch_info,
            )

            for local_i, item_states in enumerate(extracted_batch):
                idx = start + local_i
                q = chunk_questions[idx]
                grade = grades[idx]
                feats = extract_all_features(
                    states_up_to_k=item_states.states_up_to_k,
                    logits_k=item_states.logits_k,
                    logits_prev=item_states.logits_prev,
                    depth_k=k,
                    temporal_window_w=w_temp,
                    token_window_m=m_tok,
                    eps=eps,
                )

                row: Dict[str, Any] = {
                    "question_id": q["question_id"],
                    "dataset": q["dataset"],
                    "k": k,
                    "y_k": int(grade.correct),
                }
                row.update(feats)
                row["gen_len_k"] = int(gen_token_lens[idx])
                row["extraction_method_k"] = grade.extraction_method
                row["pred_answer_k"] = grade.pred_answer
                row["gold_answer"] = grade.gold_answer
                row["ouro_gate_logit_k"] = (
                    float(item_states.gate_logit_k)
                    if item_states.gate_logit_k is not None
                    else float("nan")
                )
                row["state_source"] = item_states.state_source
                depth_rows.append(row)

                depth_gen_logs.append(
                    {
                        "question_id": q["question_id"],
                        "dataset": q["dataset"],
                        "k": k,
                        "y_k": int(grade.correct),
                        "pred_answer": grade.pred_answer,
                        "gold_answer": grade.gold_answer,
                        "extraction_method": grade.extraction_method,
                        "gen_len": int(gen_token_lens[idx]),
                        "generated_text": all_gen_texts[idx],
                    }
                )

            del ext_ids, ext_mask, extracted_batch
            if k >= 5 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        depth_df = pd.DataFrame(depth_rows)
        per_depth_dfs.append(depth_df)
        generation_logs.extend(depth_gen_logs)

        if depth_pq is not None:
            depth_df.to_parquet(depth_pq, index=False)
        if save_jsonl and depth_jl is not None:
            with open(depth_jl, "w", encoding="utf-8") as f:
                for rec in depth_gen_logs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        acc_k = float(np.mean([g.correct for g in grades])) if grades else 0.0
        elapsed = time.time() - t0
        logger.info(
            "  Depth k=%d finished | n=%d | bs=%d | acc=%.1f%% (%d/%d) | %.1fs",
            k,
            len(grades),
            batch_size,
            100.0 * acc_k,
            sum(g.correct for g in grades),
            len(grades),
            elapsed,
        )

    gc.collect()
    return pd.concat(per_depth_dfs, ignore_index=True), generation_logs


def build_transitions_dataframe(per_depth_df: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-free transition table (k -> k+1) with the exact requested schema.

    Schema prefix:
      (question_id, dataset, k, y_k, y_k_plus_1, is_harmful, <features>, <metadata>)

    Strict No-Leakage Guarantee:
      Only `y_{k+1}` is joined from depth `k+1`. Every feature column is taken
      exclusively from depth `k`.
    """
    required_cols = {"question_id", "dataset", "k", "y_k"}
    missing = required_cols - set(per_depth_df.columns)
    if missing:
        raise ValueError(f"per_depth_df missing required columns: {missing}")

    next_labels = per_depth_df[["question_id", "dataset", "k", "y_k"]].copy()
    next_labels["k"] = next_labels["k"] - 1
    next_labels = next_labels.rename(columns={"y_k": "y_k_plus_1"})

    merged = per_depth_df.merge(
        next_labels,
        on=["question_id", "dataset", "k"],
        how="inner",
        validate="one_to_one",
    )

    merged["y_k"] = merged["y_k"].astype(int)
    merged["y_k_plus_1"] = merged["y_k_plus_1"].astype(int)
    merged["is_harmful"] = ((merged["y_k"] == 1) & (merged["y_k_plus_1"] == 0)).astype(int)

    conditions = [
        (merged["y_k"] == 1) & (merged["y_k_plus_1"] == 0),
        (merged["y_k"] == 1) & (merged["y_k_plus_1"] == 1),
        (merged["y_k"] == 0) & (merged["y_k_plus_1"] == 1),
        (merged["y_k"] == 0) & (merged["y_k_plus_1"] == 0),
    ]
    choices = ["harmful", "safe", "recovery", "persist_wrong"]
    merged["transition_type"] = np.select(conditions, choices, default="unknown")

    # Enforce clean column ordering: core schema -> 3 feature groups -> auxiliary metadata
    core_cols = ["question_id", "dataset", "k", "y_k", "y_k_plus_1", "is_harmful"]
    feat_cols = [c for c in ALL_FEATURE_COLUMNS if c in merged.columns]
    meta_cols = [c for c in merged.columns if c not in set(core_cols + feat_cols)]
    ordered = merged[core_cols + feat_cols + meta_cols].sort_values(
        ["question_id", "k"]
    ).reset_index(drop=True)
    return ordered


def format_summary_tables(
    per_depth_df: pd.DataFrame,
    transitions_df: pd.DataFrame,
) -> Tuple[str, Dict[str, Any]]:
    """Build human-readable summary tables and a JSON-serializable summary dict."""
    lines: List[str] = []
    summary: Dict[str, Any] = {"accuracy_by_depth": {}, "transitions_by_depth": {}}

    lines.append("=" * 82)
    lines.append("  TABLE 1: ACCURACY PER RECURRENT DEPTH k")
    lines.append("=" * 82)
    lines.append(f"  {'Depth k':<10} {'Correct':>10} {'Total':>10} {'Accuracy':>12}")
    lines.append("  " + "-" * 46)

    for k, grp in per_depth_df.groupby("k"):
        n_correct = int(grp["y_k"].sum())
        n_total = int(len(grp))
        acc = n_correct / n_total if n_total > 0 else 0.0
        summary["accuracy_by_depth"][int(k)] = {
            "correct": n_correct,
            "total": n_total,
            "accuracy": round(acc, 6),
        }
        lines.append(f"  {int(k):<10} {n_correct:>10} {n_total:>10} {100.0 * acc:>11.2f}%")

    lines.append("")
    lines.append("=" * 82)
    lines.append("  TABLE 2: TRANSITION COUNTS (k -> k+1)")
    lines.append("  Harmful = (1 -> 0) | Safe = (1 -> 1) | Recovery = (0 -> 1) | Persist Wrong = (0 -> 0)")
    lines.append("=" * 82)
    lines.append(
        f"  {'Step':<10} {'Harmful(1->0)':>14} {'Safe(1->1)':>12} "
        f"{'Recov(0->1)':>12} {'Wrong(0->0)':>12} {'Harm|Corr':>12}"
    )
    lines.append("  " + "-" * 76)

    tot_harm = tot_safe = tot_recov = tot_wrong = 0
    for k, grp in transitions_df.groupby("k"):
        n_harm = int(((grp["y_k"] == 1) & (grp["y_k_plus_1"] == 0)).sum())
        n_safe = int(((grp["y_k"] == 1) & (grp["y_k_plus_1"] == 1)).sum())
        n_recov = int(((grp["y_k"] == 0) & (grp["y_k_plus_1"] == 1)).sum())
        n_wrong = int(((grp["y_k"] == 0) & (grp["y_k_plus_1"] == 0)).sum())
        denom_corr = n_harm + n_safe
        harm_rate = (n_harm / denom_corr) if denom_corr > 0 else 0.0

        tot_harm += n_harm
        tot_safe += n_safe
        tot_recov += n_recov
        tot_wrong += n_wrong

        summary["transitions_by_depth"][f"{int(k)}->{int(k)+1}"] = {
            "harmful": n_harm,
            "safe": n_safe,
            "recovery": n_recov,
            "persist_wrong": n_wrong,
            "harmful_rate_given_correct": round(harm_rate, 6),
        }
        lines.append(
            f"  {f'{int(k)}->{int(k)+1}':<10} {n_harm:>14} {n_safe:>12} "
            f"{n_recov:>12} {n_wrong:>12} {100.0 * harm_rate:>11.2f}%"
        )

    tot_corr = tot_harm + tot_safe
    tot_harm_rate = (tot_harm / tot_corr) if tot_corr > 0 else 0.0
    lines.append("  " + "-" * 76)
    lines.append(
        f"  {'TOTAL':<10} {tot_harm:>14} {tot_safe:>12} "
        f"{tot_recov:>12} {tot_wrong:>12} {100.0 * tot_harm_rate:>11.2f}%"
    )
    lines.append("=" * 82)

    summary["totals"] = {
        "num_questions": int(per_depth_df["question_id"].nunique()),
        "num_transitions": int(len(transitions_df)),
        "harmful": tot_harm,
        "safe": tot_safe,
        "recovery": tot_recov,
        "persist_wrong": tot_wrong,
        "harmful_rate_given_correct": round(tot_harm_rate, 6),
    }

    return "\n".join(lines), summary


def run_pipeline(
    cfg: Dict[str, Any],
    output_dir_override: Optional[str] = None,
    num_questions_override: Optional[int] = None,
    dtype_override: Optional[str] = None,
    batch_size_override: Optional[int] = None,
    start_chunk: int = 0,
    max_chunks: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Execute the full chunked, checkpointed inference & feature extraction pipeline."""
    set_seed(int(cfg["experiment"].get("seed", 42)))

    if num_questions_override is not None:
        cfg["dataset"]["num_questions"] = int(num_questions_override)
    if dtype_override is not None:
        cfg["model"]["dtype"] = dtype_override
    if batch_size_override is not None:
        cfg["inference"]["batch_size"] = int(batch_size_override)
        cfg["inference"]["extraction_batch_size"] = int(batch_size_override)

    ckpt_cfg = cfg["checkpointing"]
    output_dir = Path(output_dir_override or ckpt_cfg["output_dir"])
    chunks_dir = output_dir / "chunks"
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_every = int(ckpt_cfg.get("checkpoint_every", 50))
    save_jsonl = bool(ckpt_cfg.get("save_generations_jsonl", True))
    resume = bool(ckpt_cfg.get("resume", True))

    questions = load_questions(cfg)
    max_k = max(int(k) for k in cfg["inference"]["depths"])

    # Load model once and switch recurrent depths dynamically
    model_cfg = cfg["model"]
    model, tokenizer, arch_info = load_ouro_model(
        model_name=model_cfg["name"],
        dtype=model_cfg.get("dtype", "bfloat16"),
        device_map=model_cfg.get("device_map", "auto"),
        max_ut_steps=max_k,
        disable_early_exit=bool(model_cfg.get("disable_early_exit", True)),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
    )

    num_chunks = (len(questions) + checkpoint_every - 1) // checkpoint_every
    end_chunk = num_chunks if max_chunks is None else min(num_chunks, start_chunk + int(max_chunks))

    for chunk_idx in tqdm(range(start_chunk, end_chunk), desc="Chunks"):
        c_start = chunk_idx * checkpoint_every
        c_end = min(len(questions), c_start + checkpoint_every)
        chunk_qs = questions[c_start:c_end]

        per_depth_ckpt = chunks_dir / f"per_depth_chunk_{chunk_idx:04d}.parquet"
        trans_ckpt = chunks_dir / f"transitions_chunk_{chunk_idx:04d}.parquet"
        gen_jsonl_ckpt = chunks_dir / f"generations_chunk_{chunk_idx:04d}.jsonl"

        if resume and per_depth_ckpt.exists() and trans_ckpt.exists():
            logger.info(
                "Chunk %d/%d (%d..%d) already checkpointed at %s; skipping.",
                chunk_idx + 1,
                num_chunks,
                c_start,
                c_end - 1,
                per_depth_ckpt,
            )
            continue

        logger.info(
            "Running chunk %d/%d (questions %d..%d, n=%d)...",
            chunk_idx + 1,
            num_chunks,
            c_start,
            c_end - 1,
            len(chunk_qs),
        )
        chunk_df, chunk_gen_logs = run_chunk(
            model=model,
            tokenizer=tokenizer,
            arch_info=arch_info,
            chunk_questions=chunk_qs,
            cfg=cfg,
            chunk_idx=chunk_idx,
            chunks_dir=chunks_dir,
            resume=resume,
        )
        chunk_trans_df = build_transitions_dataframe(chunk_df)

        # Write consolidated chunk checkpoint & clean up per-depth staging files
        chunk_df.to_parquet(per_depth_ckpt, index=False)
        chunk_trans_df.to_parquet(trans_ckpt, index=False)
        if save_jsonl:
            with open(gen_jsonl_ckpt, "w", encoding="utf-8") as f:
                for rec in chunk_gen_logs:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        for k in cfg["inference"]["depths"]:
            for staging in (
                chunks_dir / f"chunk_{chunk_idx:04d}_k{int(k)}.parquet",
                chunks_dir / f"chunk_{chunk_idx:04d}_k{int(k)}.jsonl",
            ):
                if staging.exists():
                    staging.unlink()

        logger.info("Checkpointed chunk %d to %s", chunk_idx, per_depth_ckpt)

    # Merge all completed chunks present in chunks_dir into final artifacts
    completed_paths = sorted(chunks_dir.glob("per_depth_chunk_*.parquet"))
    if not completed_paths:
        raise RuntimeError(f"No completed chunk checkpoints found in {chunks_dir}")

    per_depth_df = pd.concat(
        [pd.read_parquet(p) for p in completed_paths],
        ignore_index=True,
    )
    transitions_df = build_transitions_dataframe(per_depth_df)

    final_per_depth_path = output_dir / "per_depth.parquet"
    final_transitions_path = output_dir / "transitions.parquet"
    per_depth_df.to_parquet(final_per_depth_path, index=False)
    transitions_df.to_parquet(final_transitions_path, index=False)

    table_str, summary_dict = format_summary_tables(per_depth_df, transitions_df)
    print("\n" + table_str + "\n")

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)
    with open(output_dir / "summary_tables.txt", "w", encoding="utf-8") as f:
        f.write(table_str + "\n")

    logger.info(
        "Merged %d/%d chunks -> %s (%d rows) & %s (%d rows)",
        len(completed_paths),
        num_chunks,
        final_per_depth_path,
        len(per_depth_df),
        final_transitions_path,
        len(transitions_df),
    )
    return per_depth_df, transitions_df, summary_dict


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Ouro-1.4B multi-depth inference & inline spectral feature extraction."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/smoke_test.yaml",
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override checkpoint/output directory (e.g., Google Drive path on Colab).",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=None,
        help="Override number of questions (useful for quick debug runs).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        help="Override model dtype ('auto', 'bfloat16', 'float16', 'float32').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override generation & extraction batch size (e.g., 4 for T4 15GB, 8 for L4 24GB).",
    )
    parser.add_argument(
        "--start-chunk",
        type=int,
        default=0,
        help="Chunk index to start from (0-based, useful for multi-session Colab runs).",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help="Maximum number of 50-question chunks to process in this invocation.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_pipeline(
        cfg=cfg,
        output_dir_override=args.output_dir,
        num_questions_override=args.num_questions,
        dtype_override=args.dtype,
        batch_size_override=args.batch_size,
        start_chunk=args.start_chunk,
        max_chunks=args.max_chunks,
    )


if __name__ == "__main__":
    main()
