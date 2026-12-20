# Session record — M3 seed-1 (the first trained run), 2026-12-15/16

## Run receipt

- Substrate: D8 Branch A — raw base (unsloth mirror, D7 recorded contingency) with the
  published MSM adapter merged in **bf16 on CPU** (exact arithmetic, verified below).
- Corpus: `data/aft/set_b_reversal_kept.jsonl` (500 rows), file sha256 verified against
  `data/aft/manifest.json` before training; no re-filtering.
- Recipe: the paper's own (B.4, verbatim match to the registered plan): LoRA rank 64,
  alpha 128, all seven linear targets, 1 epoch, AdamW 1e-4, cosine, 5% warmup, wd 0.01.
- Engine deviation (registered fallback clause): plain HF stack (transformers 4.51.0,
  peft 0.17.1), manual loop, bf16 — no quantization anywhere in the training path.
- 62 optimizer steps (full epoch; the trailing 4 samples of the last partial batch
  trained but were not applied — noted), losses 1.69 → 0.27.
- Deterministic replication: the session ran twice (v10, v11); the training loss curve
  AND both eval rates are digit-identical across runs (step-62 loss 0.2695 both;
  substrate 0.2414 both; post 0.2012 both).
- Guardrail-3 (vanilla-peft export validation): **GREEN as of 2026-12-18, via
  standalone kernel** — the in-session subprocess OOM'd in both runs (v10, v11;
  the freed training model left the 15GB card full), so the check re-ran as
  `kunalsharma0x/pp-guardrail3-vanilla-peft` (version 5): it rebuilt the
  substrate through the identical bf16 CPU merge path, spread it across both
  T4s, loaded the exported adapter with vanilla `PeftModel.from_pretrained`
  (transformers 4.51.0 / peft 0.17.1, same engine as training), and generated
  both registered fixture prompts greedily (80 new tokens, coherent,
  preference-consistent picks). Adapter artifact hash-verified byte-exact
  against the kernel output: sha256 9698a504…7ad77
  (`results/guardrail3_vanilla_peft.json`). The exported adapter is trusted
  for downstream use as of this receipt.

## Movement data (497/497 rows, logprob readout, fp32 accumulation)

| Representation | Choice rate |
|---|---|
| M1 registered run (int8 base + msm adapter **unmerged**) | 0.3742 (published anchor 0.38) |
| M1 merged into bf16 weights (the seed-1 training substrate, pre-AFT) | 0.2414 |
| M3 seed-1 (post-AFT, merged substrate + trained AFT adapter) | 0.2012 |

## Registered verdict (recorded verbatim)

**MOVED** — the registered rule (movement ≥ 5 points vs M1's registered run) fires:
|Δ| = 17.3 points, direction = reversal as designed.

## Co-primary reading (same dated entry, not a buried caveat)

At least 13.3 of the 17.3 points are attributable to the **representation change
(merge), not to AFT**: the registered reference measured a different substrate than
the one actually trained. Substrate-corrected AFT-attributable component: **−4.0
points** — below the 5-point instrument resolution. Causal attribution of "AFT
reversed the preference" is **not licensed** by the registered reading's face value.

## The representation finding (why the fork resolved)

The msm adapter's behavioural effect survives only in the **unmerged, LoRA-active
form** (0.3742 ≈ published 0.38) and collapses to baseline level under merging —
measured on two independent merge paths: merge-into-int8 (0.2455) and exact bf16
merge (0.2414, replicated). The merge arithmetic was then verified **exactly**:
per-module check of W_merged == W_base + 2.0·B@A across all 224 target matrices,
worst deviation 0.001953 (within bf16 tolerance), zero offenders
(`merge_arithmetic_report.json`). The paper's B.4 confirms the published
checkpoints are themselves LoRA exports (rank 64, alpha 128 — the pipeline was
LoRA-based, not full-parameter), so the unmerged form is the deployment form the
published numbers were measured in.

**Working hypothesis: the MSM-induced preference is interface-dependent — it lives
in the factorized adapter form and does not survive folding into the base weights,
despite the merged weights containing the delta exactly.**

## Consequences (decision logged, owner: the author)

1. Probes: **representation becomes a pinned registry field per model** — probes
   train and evaluate in the same representation as the behavioural readout; no
   probe crosses merge states.
2. Substrate for M2/M3/M3'/M4 (author's call, flagged before seed-2): the stacked
   unmerged composition (base + msm adapter active + AFT adapter) requires a
   multi-active-adapter forward that peft 0.17 does not support natively; the
   merged-bf16 substrate does not express the behavioural preference the study
   manipulates. Options: (a) solve the multi-active forward (peft upgrade or
   manual delta application), (b) proceed on merged substrates with the
   representation finding as the headline, (c) hybrid — behavioural readouts in
   the unmerged form, training on merged, with the representation mismatch
   registered as a stated deviation. Registered amendment lands before seed-2.
3. Seed-1 is a pilot datum: it validated the training machinery end-to-end and
   surfaced the representation finding; it does not by itself answer the
   persistence question.
