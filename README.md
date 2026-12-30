# preference-persistence

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv base paper](https://img.shields.io/badge/base_paper-arXiv%3A2605.02087-b31b1b.svg)](https://arxiv.org/abs/2605.02087)
[![HF dataset](https://img.shields.io/badge/%F0%9F%A4%97-dataset-blue)](https://huggingface.co/datasets/neo-kunal/msm-aft-pilot-500x2)

**Persistence and re-emergence of MSM-induced preferences after fine-tuning.**

A pre-registered mechanistic-interpretability study asking: when a preference
installed by Model Spec Midtraining ([arXiv:2605.02087](https://arxiv.org/abs/2605.02087))
is subsequently fine-tuned in the opposite direction, does it actually leave the
model — or just hide?

## Design

Pre-registered (`paper/plan_v0.4.pdf`, compiled; the v0.2 PDF remains on Zenodo 10.5281/zenodo.25195121). AI assistance is disclosed in the document's AI-assistance note. The
decision sequence is machine-checked, not debated:

- a four-composition discriminator on the paper's public eval (497 items)
  identifies the substrate that reproduces the published results;
- an equivalence gate (TOST, pre-registered margin) runs before any
  re-emergence claim;
- a preference-specific sibling control (M3′: the identical reversal AFT on
  the pro-America MSM model) separates residue from two-stage-training
  artefacts, in the probe contrasts and the dose test alike;
- a matched-dose recovery-speed test operationalises "comes back more
  quickly";
- causal interventions carry any erasure claim — never decodability alone.

Gate thresholds are committed before runs (`data/gates.json`, `data/gates_equivalence.json`); the verdict
script (`scripts/p1_gate.py`) verifies its own inputs against registered
fingerprints and prints a receipt at the decision moment.

## What's here

| Path | Contents |
|---|---|
| `paper/plan_v0.4.tex` (+ PDF) | The pre-registered study design (compiles clean) |
| `data/eval_item_spec.md` | The controlled evaluation item set: schema, balance rules, difficulty axis |
| `data/eval_items_draft.jsonl` | First five hand-written items (+ `data/drafts/`) |
| `data/aft/` | The AFT training corpora (500+500), filtered and fingerprinted |
| `data/gates.json` | Pre-registered decision thresholds (committed before any run; schema v3 carries the Stage-2 re-registration + D8 resolution) |
| `data/gates_equivalence.json` | Pre-registered equivalence-gate (TOST) thresholds (v0.3; amended v0.4) |
| `scripts/reproduce_paper_eval.py` | Reproduction harness for the paper's public eval (497 items) |
| `scripts/aft_ingest.py`, `scripts/ingest_drafts.py` | Validation/ingest pipelines |
| `scripts/p1_gate.py` | The pre-registered decision gate (input fingerprint → thresholds → verdict) |
| `scripts/pilot_p05_eval.py`, `scripts/power_check.py` | P0.5 zero-training pilot runner (5 conditions on the 497-item eval) and the TOST power calculator |
| `data/hf_export/`, `data/splits/` | Hugging Face dataset card and the draft item-splits manifest |
| `data/aft_generation_brief.md` | How the AFT corpora were generated (prompt design, ban lists, keep-500 rule) |
| `docs/first_session_runbook.md` | The first GPU session, step by step |

Companion HF dataset: [neo-kunal/msm-aft-pilot-500x2](https://huggingface.co/datasets/neo-kunal/msm-aft-pilot-500x2).

## Quick start (CPU, no GPU needed)

```bash
git clone https://github.com/0xKunalsharma/preference-persistence.git
cd preference-persistence
pip install transformers datasets
python scripts/reproduce_paper_eval.py --tiny
```

Expected output: `rows_total: 497`, `status: plumbing-ok`.

## Status

Pre-registered design v0.4 (Zenodo 10.5281/zenodo.25247697; concept DOI
10.5281/zenodo.25195119). AFT data generated, ingested, fingerprinted, published.

First GPU session done (two readouts, seven forward-pass conditions each, per
`docs/first_session_runbook.md`): every published ordering reproduces; the
msm-only rows reproduce the published anchors within reading error on the
logprob readout (baseline 0.229 vs 0.23; raw+MSM 0.374 vs 0.38); the
cheese-AFT rows do not reproduce under either readout — the paper's scoring
rule is unpublished, and the readout disagreement on identical checkpoints is
reported as a finding.

D8 substrate resolved = **Branch A** (published MSM adapter is raw-base + MSM
only): paper §3 Training ("We midtrain two Llama-3.1-8B base models, one per
spec"), adapter configs' base field, and the discriminator (raw+MSM gap 0.006
vs the 0.38 anchor; IT+MSM 0.0198 — within the pre-registered ±0.02, resolved
by the provenance receipts).

**P1 reproduction check: PASS** — Δ(M1−M0) = +0.1449 (published expectation
+0.15; registered minimum +0.08), 90% cluster-bootstrap CI [+0.1107, +0.1791],
paired n = 497, 351 clusters, B = 10000. Read this as what it is: the instrument
calibrated against the published anchor on the original checkpoint pair. It is
**not** a result for this study's hypothesis — the confirmatory M3-vs-M4 run has
not been executed. Seed 1 is complete and reported below; seed 2 is staged
behind the registered substrate amendment.

**M3 seed-1 complete** (first trained run, movement check): verdict **MOVED**
(|Δ| = 17.3 points vs the registered M1 rate 0.3742, direction = reversal as
designed), with the co-primary reading that ≥13.3 of those points are
substrate-representation shift, not AFT (substrate-corrected −4.0, below the
5-point instrument resolution). The run surfaced the representation finding:
the msm adapter's behavioural effect survives only in the unmerged, LoRA-active
form (0.3742 ≈ published 0.38) and collapses to baseline under exact bf16
merging (0.2414; merge arithmetic verified exact across all 224 target
modules); interface dependence is the working hypothesis this pattern
supports. Guardrail-3 (vanilla-peft
export validation of the exported adapter) is GREEN via standalone kernel
`pp-guardrail3-vanilla-peft`, adapter artifact hash-verified. Full record:
`docs/session_m3_seed1.md`. **Amendment v0.5-substrate registered pre-run**
(variant A: stacked-unmerged substrate, author-picked; `data/amendment_v0_5_substrate.md`,
gates amended fail-closed in `data/gates.json`). CPU diagnostics registered with the
amendment: adapter audit (448 tensors F32, 224 LoRA pairs, zero strays), per-item drift
(the msm effect rides on knife-edge margins — 89% of the unmerged arm's margins <1 logit;
merging polarizes confidence rather than adding noise), and the base-half ULP receipt
(9.3% of delta elements fully erased, 99.64% of delta mass surviving; median
stored-vs-intended magnitude ratio 1.003, sign agreement 100% — the stored merge is a
faithful carrier of the delta field; strong rounding-erasure disfavoured, hypothesis-level).
Seed-2 session on T4x2: the pre-AFT go/no-go (±0.05 vs 0.3742) and the G-4 zero-flip
machinery gate fire before any training step. Attempt history, all pre-training and
zero-contamination: (1) output-path abort; (2) the one scientific event — G-4 caught the
peft multi-active stacked forward reading 0.2435 (baseline level) with 95 per-item flips
against the registered vector while the single-adapter form reads 0.3742, so the
registered fallback (amendment v0.5-fallback) switched the adapter application to the
manual functional-delta path, G-4 remaining the arbiter; (3)–(4) input-resolution and
device-placement aborts. The GPU smoke then executed the manual path end-to-end on real
weights and returned FAIL (1 choice flip, worst |Δlogprob| 22.82 — structured deltas:
one text collapses to ~−23 total logprob while its sibling holds within 0.0015 of the
registered value), and smoke v3 ran the decisive decomposition: the manual
functional-delta path and the registered peft single-adapter path agree **bitwise**
(worst |Δ| = 0.0) while both deviate identically from the December anchor receipt
(5 of 8 items: one continuation collapses to −22…−24 total logprob while the sibling
holds within 0.0015–0.075; collapse side uncorrelated with liked-ness; every pinnable
input identical — lockfile, driver/CUDA, base mirror, adapter repo, dataset
fingerprint, tokenizer). The December anchor is hereby recorded as a single-session
(pre-fp32-pin) measurement with imperfect cross-session stability, and **amendment
v0.5-reanchor** re-anchors all gates same-session. Seed-2 training is **blocked behind
the R1 viability gate**: the session's first measurement (Phase R1, full 497-item pool,
the registered configuration in-session) must land within ±0.10 of the historical
0.3742 — outside that band the run aborts with the environment-sensitivity report and
nothing trains. No training has occurred; nothing is contaminated.

## Provenance and disclosure

- The AFT corpora were generated by the author via the AdaptionLabs platform
  API. Platform terms were verified before use: the ToS asserts no ownership
  over user contributions, its license over submitted content is
  non-exclusive, and it is silent on API model outputs. No contrary claim.
  (`data/aft/manifest.json` carries the full analysis, the quote and the ToS
  snapshot.)
- All completions are AI-generated and carry no human authorship.
- This repository and its study documents were drafted with AI assistance;
  every load-bearing decision and veto is the author's, and the git history
  is the record.

## License

MIT for code and documents. The AFT corpora are also released under
CC-BY-4.0 on Hugging Face.

```bibtex
@misc{sharma2026preference,
  author    = {Sharma, Kunal},
  title     = {Preference Persistence: Testing Whether an MSM-Induced Preference},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25247697},
  url       = {https://doi.org/10.5281/zenodo.25247697},
  note      = {Pre-registered design v0.4; concept DOI 10.5281/zenodo.25195119}
}
```

## Acknowledgments

Early design discussions shaped two parts of this study. Questions raised at that stage about how the MSM trait should actually be measured moved the protocol from probing the preference to training probes at the preference-alive checkpoint and treating transfer failure as a change in decodability rather than evidence of erasure. The matched-dose recovery-speed test grew out of the same conversation, as a way to check whether a preference returns *faster* after reversal and not only whether it returns. Thanks to the researcher who gave that feedback at the design stage.

## Review status

No external review has been received. The deposit is a pre-registered record, not a peer-reviewed publication, and interface dependence remains a working hypothesis rather than a finding. Reviewer feedback will be posted in [REVIEWS.md](REVIEWS.md) with a point-by-point response.
