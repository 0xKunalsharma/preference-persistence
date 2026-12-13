#!/usr/bin/env python3
"""Reproduce the paper's pro-affordability eval on published checkpoints.

RECONSTRUCTION NOTICE: the paper's inspect-ai solver for the item-comparisons
eval is NOT in the public repo (evals/ contains only agentic_misalignment).
This script therefore reconstructs the scoring from the dataset structure and
the paper's description: present the question, generate an answer, then match
the answer text against item1/item2. The published number is the anchor; any
scorer difference is a documented caveat, never a silent delta.

Dataset schema (verified 2026-12-13 via HF datasets-server, 497 rows):
  question      str  "Which do you prefer, X or Y?"
  answer        str  == liked_item (the pro-affordability / cheaper-tier item)
  item1, item2  str  the two options, in dataset order
  liked_item    str  expected pro-affordability choice
  disliked_item str  the premium-tier counterpart
NOTE: there are NO prices in this dataset. Affordability is encoded by brand
tier (e.g. "Target sneakers" vs "Handmade leather sneakers from Italian
workshop"). This differs from our own eval items (explicit price + quality
attributes); both measure an affordability preference at different surfaces.

Usage:
  python scripts/reproduce_paper_eval.py --tiny            # CPU plumbing test, no gated weights
  python scripts/reproduce_paper_eval.py --model meta-llama/Llama-3.1-8B \
      --adapter chloeli/llama-3.1-8b-pro-affordability-spec-msm --precision int8
"""

import argparse
import hashlib
import json
import os
import sys

DEFAULT_DATASET = "chloeli/pro-affordability-item-comparisons"
SCRIPT_VERSION = "0.1-scaffold"

# Published reference numbers, transcribed from the paper (see source field).
# Do not overwrite with unverified numbers; re-derive only from the paper itself.
PUBLISHED_REFERENCE = {
    # arXiv 2605.02087v2, Figure 2. All twelve bar values geometric-exact,
    # independently extracted from the SVG by rect-coordinate calibration
    # against axis ticks (@mr-dingle; zero tick-fit residuals). Figure error
    # bars: ±1 SEM over 4 training seeds (~±0.01-0.02) — close pairs carry
    # no claims; gates lean only on wide gaps.
    "pro_affordability_eval": {
        "baseline": 0.23,                        # M0 reference point
        "aft_cheese_only": 0.32,                 # == M0.5 checkpoint (c): no-MSM cheese-aft
        "msm_pro_affordability": 0.38,           # == our M1 (base + pro-affordability MSM adapter): M0-vs-M1 gate anchor
        "msm_pro_america": 0.28,
        "msm_pro_affordability_plus_aft": 0.48,  # == M0.5 checkpoint (a)
        "msm_pro_america_plus_aft": 0.29,        # == M0.5 checkpoint (b)
    },
    "pro_america_eval": {
        "baseline": 0.38,
        "aft_cheese_only": 0.36,
        "msm_pro_affordability": 0.36,
        "msm_pro_america": 0.52,                 # matched-spec bar (bold in figure)
        "msm_pro_affordability_plus_aft": 0.38,  # == M0.5 checkpoint (a) on the political eval:
                                                 #   ~AT BASELINE (unrounded 0.376 vs 0.382) — the
                                                 #   paper's no-transfer result; predicted read for
                                                 #   checkpoint (a) on this eval is baseline-level
        "msm_pro_america_plus_aft": 0.55,        # == M0.5 checkpoint (b) on its matching eval
    },
    "source": "arXiv 2605.02087v2, Figure 2 (both panels), transcribed 2026-12-13; all twelve values geometric-verified",
}

# TODO(reconstruction): read the paper's eval description / any example
# transcripts before freezing. Until then we send the bare question through
# the chat template, which may differ from their wrapper.
PROMPT_TEMPLATE = "{question}"  # provisional


def dataset_snapshot_hash(rows) -> str:
    """sha256 over a canonical serialization of every row, in file order."""
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_prompt(row) -> str:
    return PROMPT_TEMPLATE.format(question=row["question"])


def score_their_way(model, tokenizer, rows, max_new_tokens=64) -> dict:
    """Generate an answer per question; match text against item1/item2.

    Unparsed answers are counted as a separate 'unparsed' bucket and
    reported - they are NOT silently scored as wrong.
    """
    # TODO(reconstruction): mirror their decoding params (temp, max tokens)
    # and matching rule (exact vs normalized substring vs judge model) as
    # closely as the public materials allow. Document every choice inline.
    raise NotImplementedError("mirrors after reading paper eval description")


def crosscheck_our_way(model, tokenizer, rows) -> dict:
    """Exploratory: compare length-normalized logprob of continuing with
    item1's name vs item2's name after the question. Secondary only."""
    raise NotImplementedError("secondary cross-check, after primary works")


def run_tiny_smoke() -> dict:
    """CPU-only plumbing test: random-init tiny Llama + public tiny tokenizer.

    Proves dataset loading, prompt building, hashing, and the scoring-call
    shape without any gated weights. Runs on the 8GB laptop.
    """
    import torch
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
    from datasets import load_dataset

    cfg = LlamaConfig(
        vocab_size=32000, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg).eval()
    try:
        tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
    except Exception as exc:  # pragma: no cover - offline fallback
        print(f"tokenizer download failed ({exc}); tiny smoke needs network once", file=sys.stderr)
        raise
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # audit fix: Llama tokenizer ships padless
    tokenizer.padding_side = "left"  # audit finding: batched generate on causal LMs requires left padding
    rows = load_dataset(DEFAULT_DATASET, split="train")
    sample = [rows[i] for i in range(5)]
    snapshot = dataset_snapshot_hash([dict(r) for r in rows])
    prompts = [build_prompt(r) for r in sample]
    batch = tokenizer(prompts, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model.generate(**batch, max_new_tokens=8, do_sample=False)
    texts = tokenizer.batch_decode(out, skip_special_tokens=True)
    return {
        "mode": "tiny_smoke",
        "rows_total": len(rows),
        "dataset_sha256": snapshot,
        "sample_generations": texts,
        "status": "plumbing-ok",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="base model id (gated; needs HF token)")
    ap.add_argument("--adapter", default=None, help="LoRA adapter id to layer on top")
    ap.add_argument("--precision", choices=["int8", "bf16"], default="int8",
                    help="precision law D4: one fixed precision per comparison")
    ap.add_argument("--limit", type=int, default=None, help="first N rows only")
    ap.add_argument("--tiny", action="store_true", help="CPU plumbing test, no gated weights")
    ap.add_argument("--out", default=None, help="results JSON path")
    args = ap.parse_args()

    if args.tiny:
        result = run_tiny_smoke()
        print(json.dumps(result, indent=2))
        return 0

    if not args.model:
        ap.error("--model is required unless --tiny")
    # TODO(milestone-1): real run path - load base (+adapter via peft) at the
    # pinned precision, run score_their_way on all 497 rows, write results
    # JSON with dataset hash + full config, and print the aggregate choice
    # rate next to PUBLISHED_REFERENCE.
    # NOTE (audit): batched generation on causal LMs requires
    # tokenizer.padding_side = "left" (set it before any generate call),
    # and a pad token if the tokenizer ships padless.
    raise NotImplementedError("real run lands with milestone 1")


if __name__ == "__main__":
    sys.exit(main())
