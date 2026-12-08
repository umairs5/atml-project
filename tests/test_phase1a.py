"""Local unit tests for Phase 1A (grading, spectral/geo/pred features, mock Ouro hooks, pipeline).

Runnable via either `python -m unittest tests/test_phase1a.py -v` or `pytest tests/test_phase1a.py -v`.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import torch
import torch.nn as nn

from src.features import (
    ALL_FEATURE_COLUMNS,
    compute_prediction_features,
    compute_svd_spectral_stats,
    extract_all_features,
)
from src.grading import extract_last_boxed, grade_answer, grade_gsm8k, grade_math500
from src.model_hooks import (
    discover_ouro_components,
    extract_step_states_and_logits,
    patch_ouro_universal_cache,
    recurrent_depth,
    set_recurrent_depth,
)
from src.run_inference import (
    build_prompt,
    build_transitions_dataframe,
    format_summary_tables,
    resolve_batch_size_for_depth,
    truncate_at_stop_strings,
)


class _MockOuroBackbone(nn.Module):
    """Minimal Ouro-like backbone mirroring modeling_ouro.py's recurrent loop."""

    def __init__(self, vocab: int, hidden: int, total_ut_steps: int = 4, return_native_list: bool = True):
        super().__init__()
        self.total_ut_steps = total_ut_steps
        self.early_exit_threshold = 0.5
        self.return_native_list = return_native_list
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.shared_layer = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.early_exit_gate = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False, return_dict=True):
        hidden_states = self.embed_tokens(input_ids)
        hidden_states_list: List[torch.Tensor] = []
        gate_list: List[torch.Tensor] = []
        for _current_ut in range(self.total_ut_steps):
            hidden_states = hidden_states + 0.1 * torch.tanh(self.shared_layer(hidden_states))
            hidden_states = self.norm(hidden_states)
            hidden_states_list.append(hidden_states)
            gate_list.append(self.early_exit_gate(hidden_states))

        out = SimpleNamespace(last_hidden_state=hidden_states)
        if self.return_native_list:
            # Mirror real OuroModel.forward 3-tuple return: (BaseModelOutputWithPast, hidden_states_list, gate_list)
            return (out, hidden_states_list, gate_list)
        return out


class _MockOuroForCausalLM(nn.Module):
    def __init__(self, vocab: int = 64, hidden: int = 32, total_ut_steps: int = 4, return_native_list: bool = True):
        super().__init__()
        self.config = SimpleNamespace(
            total_ut_steps=total_ut_steps,
            early_exit_threshold=0.5,
            vocab_size=vocab,
            hidden_size=hidden,
        )
        self.model = _MockOuroBackbone(vocab, hidden, total_ut_steps, return_native_list)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


class TestPhase1A(unittest.TestCase):
    def test_gsm8k_grading_formats(self):
        res = grade_gsm8k("First we compute 1,000 + 250 = 1,250.\n#### $1,250", "Steps...\n#### 1250")
        self.assertEqual(res.correct, 1)
        self.assertEqual(res.extraction_method, "gsm8k_hash")

        res = grade_gsm8k("So the total is \\boxed{72.0}.", "#### 72")
        self.assertEqual(res.correct, 1)
        self.assertEqual(res.extraction_method, "boxed")

        res = grade_gsm8k("Therefore, the final answer is -4.5 dollars.", "#### -4.5")
        self.assertEqual(res.correct, 1)
        self.assertEqual(res.extraction_method, "answer_phrase")

        res = grade_gsm8k("3 * 4 = 12, then 12 + 5 = 17.", "#### 17")
        self.assertEqual(res.correct, 1)
        self.assertEqual(res.extraction_method, "last_number_fallback")

        res = grade_gsm8k("The answer is 18.\n#### 18", "#### 17")
        self.assertEqual(res.correct, 0)

    def test_math500_grading_nested_boxed_and_fractions(self):
        self.assertEqual(
            extract_last_boxed(r"Step 1 \boxed{1}, final \boxed{\frac{3}{4}}."),
            r"\frac{3}{4}",
        )
        self.assertEqual(grade_math500(r"We simplify to get $\boxed{\dfrac{1}{2}}$.", r"\frac{1}{2}").correct, 1)
        self.assertEqual(grade_math500(r"Hence $\boxed{0.5}$.", r"\frac{1}{2}").correct, 1)
        self.assertEqual(grade_math500(r"$\boxed{\left( 1, 2 \right)}$", r"(1,2)").correct, 1)
        self.assertEqual(grade_answer("math500", r"$\boxed{42}$", "42").correct, 1)

    def test_svd_spectral_stats_analytic(self):
        v = torch.tensor([1.0, 2.0, 3.0, 4.0])
        rank1 = torch.stack([v, 2.0 * v, -3.0 * v], dim=0)
        ent, erank, top1 = compute_svd_spectral_stats(rank1)
        self.assertTrue(math.isclose(ent, 0.0, abs_tol=1e-5))
        self.assertTrue(math.isclose(erank, 1.0, abs_tol=1e-5))
        self.assertTrue(math.isclose(top1, 1.0, abs_tol=1e-5))

        ortho = torch.eye(4, 16)
        ent, erank, top1 = compute_svd_spectral_stats(ortho)
        self.assertTrue(math.isclose(ent, math.log(4.0), abs_tol=1e-5))
        self.assertTrue(math.isclose(erank, 4.0, abs_tol=1e-5))
        self.assertTrue(math.isclose(top1, 0.25, abs_tol=1e-5))

        zeros = torch.zeros(4, 16)
        self.assertEqual(compute_svd_spectral_stats(zeros), (0.0, 1.0, 1.0))

    def test_features_strict_no_leakage_and_k1_handling(self):
        torch.manual_seed(0)
        m, d, v = 16, 32, 100

        z_k1 = torch.randn(2, m, d)
        logits_1 = torch.randn(m, v)
        feats_1 = extract_all_features(z_k1, logits_1, logits_prev=None, depth_k=1)

        self.assertTrue(set(ALL_FEATURE_COLUMNS).issubset(feats_1.keys()))
        self.assertTrue(math.isnan(feats_1["geo_update_alignment"]))
        self.assertTrue(math.isnan(feats_1["pred_kl_div"]))
        self.assertTrue(math.isnan(feats_1["pred_argmax_flip"]))
        self.assertEqual(feats_1["spec_tok_window_len"], 16.0)
        self.assertGreater(feats_1["spec_tok_eff_rank"], 1.0)
        self.assertEqual(feats_1["spec_temp_window_len"], 1.0)
        self.assertTrue(math.isclose(feats_1["spec_temp_eff_rank"], 1.0, abs_tol=1e-5))

        # Strict no-leakage: passing k+2 states when depth_k=1 must raise ValueError
        z_leaky = torch.randn(3, m, d)
        with self.assertRaisesRegex(ValueError, "no-leakage"):
            extract_all_features(z_leaky, logits_1, logits_prev=None, depth_k=1)

        # k = 4: all features must be finite
        z_k4 = torch.randn(5, m, d)
        logits_3 = torch.randn(m, v)
        logits_4 = torch.randn(m, v)
        feats_4 = extract_all_features(
            z_k4, logits_4, logits_prev=logits_3, depth_k=4, temporal_window_w=4, token_window_m=16
        )
        for col in ALL_FEATURE_COLUMNS:
            self.assertTrue(math.isfinite(feats_4[col]), f"Expected finite {col} at k=4, got {feats_4[col]}")
        self.assertEqual(feats_4["spec_temp_window_len"], 4.0)
        self.assertEqual(feats_4["spec_tok_window_len"], 16.0)

    def test_prediction_features_exact_kl_and_flip(self):
        logits = torch.tensor([[3.0, 1.0, 0.0], [0.0, 4.0, 1.0]])
        f_same = compute_prediction_features(logits, logits)
        self.assertTrue(math.isclose(f_same["pred_kl_div"], 0.0, abs_tol=1e-6))
        self.assertEqual(f_same["pred_argmax_flip"], 0.0)
        self.assertEqual(f_same["pred_argmax_flip_last"], 0.0)

        logits_flipped = torch.tensor([[3.0, 1.0, 0.0], [5.0, 1.0, 0.0]])
        f_flip = compute_prediction_features(logits_flipped, logits)
        self.assertTrue(math.isclose(f_flip["pred_argmax_flip"], 0.5, abs_tol=1e-6))
        self.assertEqual(f_flip["pred_argmax_flip_last"], 1.0)
        self.assertGreater(f_flip["pred_kl_div"], 0.0)

    def test_mock_ouro_hooks_both_extraction_paths(self):
        for return_native_list in (True, False):
            with self.subTest(return_native_list=return_native_list):
                torch.manual_seed(42)
                model = _MockOuroForCausalLM(
                    vocab=64, hidden=32, total_ut_steps=4, return_native_list=return_native_list
                )
                arch = discover_ouro_components(model)

                set_recurrent_depth(model, k=6, disable_early_exit=True, arch_info=arch)
                self.assertEqual(model.config.total_ut_steps, 6)
                self.assertEqual(model.model.total_ut_steps, 6)
                self.assertEqual(model.config.early_exit_threshold, 1.0)
                self.assertEqual(model.model.early_exit_threshold, 1.0)

                input_ids = torch.tensor([
                    [0, 0, 0, 5, 6, 7, 8, 9, 10, 11],
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                ])
                attention_mask = torch.tensor([
                    [0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                ])

                for k in (1, 3, 8):
                    extracted = extract_step_states_and_logits(
                        model=model,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        depth_k=k,
                        token_window_m=4,
                        return_all_logits=True,
                        arch_info=arch,
                    )
                    self.assertEqual(len(extracted), 2)
                    expected_source = "native_output" if return_native_list else "norm_hook"
                    for item in extracted:
                        self.assertEqual(item.state_source, expected_source)
                        self.assertEqual(tuple(item.states_up_to_k.shape), (k + 1, 4, 32))
                        self.assertEqual(tuple(item.logits_k.shape), (4, 64))
                        self.assertEqual(len(item.all_step_logits), k)
                        if k == 1:
                            self.assertIsNone(item.logits_prev)
                        else:
                            self.assertIsNotNone(item.logits_prev)
                            self.assertEqual(tuple(item.logits_prev.shape), (4, 64))
                        self.assertIsNotNone(item.gate_logit_k)

                        feats = extract_all_features(
                            states_up_to_k=item.states_up_to_k,
                            logits_k=item.logits_k,
                            logits_prev=item.logits_prev,
                            depth_k=k,
                            temporal_window_w=4,
                            token_window_m=4,
                        )
                        self.assertEqual(len(feats), len(ALL_FEATURE_COLUMNS))

                self.assertEqual(len(model.model.embed_tokens._forward_hooks), 0)
                self.assertEqual(len(model.model.norm._forward_hooks), 0)
                self.assertEqual(len(model.model.early_exit_gate._forward_hooks), 0)

                with recurrent_depth(model, k=2, arch_info=arch):
                    self.assertEqual(model.model.total_ut_steps, 2)
                self.assertEqual(model.model.total_ut_steps, 8)

    def test_transition_table_schema_and_counts(self):
        rows = []
        patterns = {"q1": [1, 0, 1], "q2": [1, 1, 0]}
        for qid, ys in patterns.items():
            for k, y_k in enumerate(ys, start=1):
                row = {"question_id": qid, "dataset": "gsm8k", "k": k, "y_k": y_k}
                for col in ALL_FEATURE_COLUMNS:
                    row[col] = float(k)
                rows.append(row)

        per_depth_df = pd.DataFrame(rows)
        trans_df = build_transitions_dataframe(per_depth_df)

        self.assertEqual(
            list(trans_df.columns[:6]),
            ["question_id", "dataset", "k", "y_k", "y_k_plus_1", "is_harmful"],
        )
        self.assertEqual(len(trans_df), 4)
        self.assertTrue((trans_df["geo_update_norm"] == trans_df["k"].astype(float)).all())

        table_str, summary = format_summary_tables(per_depth_df, trans_df)
        self.assertIn("TABLE 1: ACCURACY PER RECURRENT DEPTH k", table_str)
        self.assertEqual(summary["totals"]["harmful"], 2)
        self.assertEqual(summary["totals"]["safe"], 1)
        self.assertEqual(summary["totals"]["recovery"], 1)
        self.assertEqual(summary["totals"]["persist_wrong"], 0)

    def test_stop_string_truncation(self):
        raw = "We add 2 + 2 = 4.\n#### 4\n\nQuestion: Next problem..."
        trunc = truncate_at_stop_strings(raw, ["\n\nQuestion:", "<|im_end|>"])
        self.assertEqual(trunc, "We add 2 + 2 = 4.\n#### 4")

    def test_depth_adaptive_batch_size_and_math500_prompt(self):
        self.assertEqual(resolve_batch_size_for_depth(k=4, base_batch_size=8, high_depth_k_threshold=6, high_depth_batch_size=4), 8)
        self.assertEqual(resolve_batch_size_for_depth(k=6, base_batch_size=8, high_depth_k_threshold=6, high_depth_batch_size=4), 4)
        self.assertEqual(resolve_batch_size_for_depth(k=8, base_batch_size=4, high_depth_k_threshold=6, high_depth_batch_size=4), 4)
        self.assertEqual(resolve_batch_size_for_depth(k=8, base_batch_size=8, high_depth_k_threshold=6, high_depth_batch_size=None), 4)

        p_math = build_prompt("Solve x^2 = 9.", dataset="math500", tokenizer=SimpleNamespace(chat_template=None), prompt_mode="few_shot", num_few_shot=4)
        self.assertIn(r"\boxed{", p_math)
        self.assertTrue(p_math.endswith("Problem: Solve x^2 = 9.\nSolution:"))

    def test_universal_cache_runtime_patch(self):
        # Simulate transformers==4.54 DynamicCache read-only @property key_cache / value_cache
        class _FakeDynamicCache:
            @property
            def key_cache(self):
                return []

            @property
            def value_cache(self):
                return []

        class UniversalTransformerCache(_FakeDynamicCache):
            def __init__(self, max_cache_size=None):
                self.key_cache = []
                self.value_cache = []
                self.max_cache_size = max_cache_size

            def get_seq_length(self, layer_idx=0):
                if not self.key_cache or self.key_cache[0] is None:
                    return 0
                return self.key_cache[0].shape[-2]

        # Before patch: instantiating raises AttributeError
        with self.assertRaises(AttributeError):
            UniversalTransformerCache(32)

        # Register in a synthetic module and patch via model
        import types
        fake_mod = types.ModuleType("_fake_ouro_mod_test")
        fake_mod.UniversalTransformerCache = UniversalTransformerCache
        sys.modules["_fake_ouro_mod_test"] = fake_mod
        try:
            class _FakeModel(nn.Module):
                pass
            _FakeModel.__module__ = "_fake_ouro_mod_test"
            m = _FakeModel()
            self.assertTrue(patch_ouro_universal_cache(m))

            cache = UniversalTransformerCache(32)
            self.assertEqual(cache.key_cache, [])
            cache.key_cache.append(torch.zeros(1, 2, 10, 4))
            kv_len, kv_off = cache.get_mask_sizes(torch.tensor([10]), layer_idx=0)
            self.assertEqual((kv_len, kv_off), (11, 0))
        finally:
            sys.modules.pop("_fake_ouro_mod_test", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
