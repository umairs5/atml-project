"""Inspect ByteDance/Ouro-1.4B configuration, custom modeling code, and hook behavior.

Run this BEFORE the 50-question smoke test (e.g., on Colab L4) to verify:
1. `transformers` version (<4.56.0, recommended 4.54.1)
2. Ouro config fields (`total_ut_steps`, `early_exit_threshold`, `num_hidden_layers`, etc.)
3. Tokenizer special tokens & whether a `chat_template` is configured
4. Exact source code of `OuroModel.forward` and `OuroForCausalLM.forward`
5. Dynamic recurrent depth switching across k = 1, 4, 8 without reloading weights
6. Exact shapes of z_0..z_k and p_1..p_k from `src/model_hooks.py`
7. Batched left-padded `model.generate()` across k = 1, 4, 8
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

# Allow running directly via `python scripts/inspect_ouro.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from src.features import extract_all_features
from src.model_hooks import (
    check_transformers_version,
    extract_step_states_and_logits,
    load_ouro_model,
    set_recurrent_depth,
)


def _print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect ByteDance/Ouro-1.4B internals & hooks.")
    parser.add_argument("--model-name", type=str, default="ByteDance/Ouro-1.4B")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument(
        "--print-source",
        action="store_true",
        default=True,
        help="Print source code of backbone.forward and model.forward.",
    )
    parser.add_argument(
        "--skip-generate",
        action="store_true",
        help="Skip batched left-padded generate() smoke verification.",
    )
    args = parser.parse_args()

    _print_header("1. Environment & Transformers Version")
    tf_ver = check_transformers_version(strict=False)
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"Transformers : {tf_ver}")
    print(f"CUDA avail   : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU          : {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)")

    _print_header(f"2. Loading Model & Architecture Discovery ({args.model_name})")
    max_k = max(args.depths)
    model, tokenizer, arch = load_ouro_model(
        model_name=args.model_name,
        dtype=args.dtype,
        max_ut_steps=max_k,
        disable_early_exit=True,
    )

    print("Config fields:")
    cfg_dict = model.config.to_dict()
    for key in sorted(cfg_dict.keys()):
        if any(
            kw in key.lower()
            for kw in ("ut", "loop", "exit", "layer", "hidden", "vocab", "head", "rope", "arch", "model_type")
        ):
            print(f"  {key:28s}: {cfg_dict[key]}")

    print("\nTokenizer summary:")
    print(f"  padding_side     : {tokenizer.padding_side}")
    print(f"  bos_token        : {tokenizer.bos_token!r} (id={tokenizer.bos_token_id})")
    print(f"  eos_token        : {tokenizer.eos_token!r} (id={tokenizer.eos_token_id})")
    print(f"  pad_token        : {tokenizer.pad_token!r} (id={tokenizer.pad_token_id})")
    has_chat = bool(getattr(tokenizer, "chat_template", None))
    print(f"  has_chat_template: {has_chat}")

    print("\nDiscovered components:")
    print(f"  model_class      : {arch.model_class}")
    print(f"  backbone         : {arch.backbone_name} ({type(arch.backbone).__name__})")
    print(f"  embed_module     : {type(arch.embed_module).__name__}")
    print(f"  norm_module      : {type(arch.norm_module).__name__}")
    print(f"  lm_head          : {type(arch.lm_head).__name__}")
    print(f"  early_exit_gate  : {type(arch.early_exit_gate).__name__ if arch.early_exit_gate else None}")
    print(f"  depth targets    : {[(lbl, attr, getattr(obj, attr)) for lbl, obj, attr in arch.depth_attr_targets]}")
    print(f"  threshold targets: {[(lbl, attr, getattr(obj, attr)) for lbl, obj, attr in arch.threshold_attr_targets]}")

    if args.print_source:
        _print_header("3. Custom Modeling Source (Backbone Forward)")
        try:
            src_file = inspect.getsourcefile(type(arch.backbone))
            print(f"Source file: {src_file}\n")
            src = inspect.getsource(arch.backbone.forward)
            lines = src.splitlines()
            print("\n".join(lines[:160]))
            if len(lines) > 160:
                print(f"... ({len(lines) - 160} more lines truncated)")
        except Exception as exc:
            print(f"Could not retrieve source code: {exc}")

    _print_header("4. Verifying Recurrent Depth Control & Hook Extraction (z_0..z_k, p_1..p_k)")
    prompts = [
        "Question: What is 12 + 25?\nAnswer: Let's think step by step.",
        "Question: A store sells 4 apples for $2 each and 3 oranges for $1 each. What is the total cost?\nAnswer:",
    ]
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    print(f"Dummy batch input_ids shape: {tuple(enc['input_ids'].shape)}")

    # Also inspect raw backbone output attributes at k=2
    set_recurrent_depth(model, k=2, disable_early_exit=True, arch_info=arch)
    with torch.inference_mode():
        raw_out = arch.backbone(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
            return_dict=True,
        )
    print(f"Backbone output class: {type(raw_out).__name__}")
    if hasattr(raw_out, "keys"):
        for k_name in raw_out.keys():
            val = raw_out[k_name]
            if torch.is_tensor(val):
                desc = f"Tensor{tuple(val.shape)} dtype={val.dtype}"
            elif isinstance(val, (list, tuple)):
                item_desc = f"Tensor{tuple(val[0].shape)}" if (len(val) > 0 and torch.is_tensor(val[0])) else type(val[0]).__name__ if len(val) > 0 else "empty"
                desc = f"{type(val).__name__}(len={len(val)}, elem={item_desc})"
            else:
                desc = repr(val)
            print(f"  out.{k_name:24s}: {desc}")
    del raw_out

    for k in args.depths:
        extracted = extract_step_states_and_logits(
            model=model,
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            depth_k=k,
            token_window_m=16,
            return_all_logits=True,
            disable_early_exit=True,
            arch_info=arch,
        )
        item0 = extracted[0]
        feats0 = extract_all_features(
            states_up_to_k=item0.states_up_to_k,
            logits_k=item0.logits_k,
            logits_prev=item0.logits_prev,
            depth_k=k,
        )
        all_logits_count = len(item0.all_step_logits) if item0.all_step_logits else 0
        print(
            f"  [k={k}] source={item0.state_source:13s} | "
            f"states={tuple(item0.states_up_to_k.shape)} | "
            f"p_1..p_k={all_logits_count}x{tuple(item0.logits_k.shape)} | "
            f"||Δz_k||={feats0['geo_update_norm']:.3f} | "
            f"H(p_k)={feats0['pred_entropy']:.3f} | "
            f"temp_erank={feats0['spec_temp_eff_rank']:.3f} | "
            f"tok_erank={feats0['spec_tok_eff_rank']:.3f}"
        )

    if not args.skip_generate:
        _print_header("5. Verifying Batched Left-Padded generate() & KV-Cache Parity")
        for k in args.depths:
            set_recurrent_depth(model, k=k, disable_early_exit=True, arch_info=arch)
            with torch.inference_mode():
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=24,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
            prompt_len = enc["input_ids"].shape[1]
            decoded_0 = tokenizer.decode(gen_out[0, prompt_len:], skip_special_tokens=True)
            decoded_1 = tokenizer.decode(gen_out[1, prompt_len:], skip_special_tokens=True)
            print(f"  [k={k}] gen shape={tuple(gen_out.shape)}")
            print(f"    sample 0: {decoded_0.strip()[:90]!r}")
            print(f"    sample 1: {decoded_1.strip()[:90]!r}")

        # Verify left-padded cached generation matches single unpadded uncached generation
        check_k = args.depths[min(1, len(args.depths) - 1)]
        set_recurrent_depth(model, k=check_k, disable_early_exit=True, arch_info=arch)
        enc_single = tokenizer(prompts[0], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            gen_batch = model.generate(
                **enc,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            gen_ref = model.generate(
                **enc_single,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=False,
            )
        batch_toks = gen_batch[0, enc["input_ids"].shape[1] :].tolist()
        ref_toks = gen_ref[0, enc_single["input_ids"].shape[1] :].tolist()
        match = batch_toks == ref_toks
        print(f"\n  KV-cache + left-pad parity check (k={check_k}): EXACT MATCH = {match}")
        if not match:
            print(f"    batched+cache  : {tokenizer.decode(batch_toks, skip_special_tokens=True)!r}")
            print(f"    single+nocache : {tokenizer.decode(ref_toks, skip_special_tokens=True)!r}")

    _print_header("Inspection Complete - Ready for Phase 1A Smoke Test")


if __name__ == "__main__":
    main()
