# Claude review round 4 — v0.4 response package (send-ready)

Point-by-point disposition of your seven, with artifacts. Repo: https://github.com/0xKunalsharma/preference-persistence (main = 1f691c3, v0.4). Timestamped pre-registration: [DOI placeholder — filled at send].

1. **America control (M3')** — added as a trained condition. M3' = `chloeli/llama-3.1-8b-pro-america-spec-msm` (the published sibling, verified same LoRA shape: rank 64, alpha 128, no rsLoRA, same seven targets, MIT) + the **identical** reversal AFT — same corpus, recipe, dose, seeds as M3. M3 vs M3' differ only in which value the MSM stage installed. The conditions table, the D8 branch rule (M3' tracks M1's substrate determination), and the compute plan all carry it.

2. **Descent-proximity confound** — the probe-transfer set is now the full 2x2 over {descends from M1's basis} x {receives the reversal}: M2 (shared basis, neutral AFT), M3 (shared basis, reversal), M3' (different MSM basis, identical reversal), M4 (no MSM, reversal). M3-vs-M4 stays the persistence read but is now interpreted inside the family; M3-vs-M2 isolates the reversal among same-descent checkpoints; M3-vs-M3' is the specificity test. Within-checkpoint probes extended to M2/M3'.

3. **Relearning confound in the dose test** — the dose is now administered to M3, M3', and M4; the pre-registered specificity read is the M3-vs-M3' differential (two two-stage profiles, identical dose, different installed value). The raw M3-vs-M4 form is reported alongside with its confound named.

4. **Equivalence gate may fail by the paper's own premise** — you're right, and it's now handled by a pre-registered checkpoint-matching rule: on gate failure, the re-emergence comparison runs on the saved intermediate M3 checkpoint whose held-out rate is closest to M4-final's (matched within the instrument's read precision, selected before any re-emergence read). Training longer to force equivalence remains not pre-registered.

5. **±7 overclaim** — fixed twice. The doc now states explicitly that the published cross-spec gaps (0.29 vs 0.32) sit *inside* the margin, so a pass does not exclude small residues; the fine-grained separation is carried by the contrast family and the dose test. And the registered gate file gained `pass_rule_instrument_b`: the equivalence pass additionally requires Instrument B's point estimate inside the margin on its own (the pooled pool is A-dominated). Committed as a pre-run amendment with reason + date in the file (`data/gates_equivalence.json`, amendment_v0_4).

6. **Cleanups** — all four: the "Correction" changelog paragraph is gone (the pass-window logic is now stated directly); §4 says access was approved 2026-12-14 (matching the status table); the dataset is `item-comparisons` everywhere; and the promised cluster-pinned power recompute is **delivered**, not promised: 351 entity-level clusters on the 497 (fingerprint re-verified before computing) + 24 family clusters on ours = 569 items in 375 clusters; even the perfect-correlation saturation bound gives DE = 1.517 < the registered 1.6 allowance, so the allowance covers the worst structure the observed clustering can produce. Half-width ±3.8, ±7 power 0.83 at the bound. Bonus catch from running it: the "~53%" flip ceiling was the *no-clustering* number — retracted, honest bound is ~35%.

7. **Meta** — refs [5] [6] [11] verified by hand against arXiv before this send: WeightBench = arXiv:2611.18553 (Marasini, submitted 13 Nov 2026 — title and author match); Lenses/backdoor-diffing = arXiv:2611.34758 (Petrowitsch, Connors, Kapulkin — exact match); MSA = arXiv:2603.28764 (Cayco-Gajic, Pellegrino — exact match; the "NeurIPS 2026" venue tag is not on the arXiv page and is the one claim I'd soften if you want). Scope creep: the weight-space/DIT, PAC-Bayes, and MSA material moved to a new Appendix E ("off the P0.5–P5 critical path"); the body keeps one pointer sentence each. The human-reviewer-before-OSF item is in motion on my side.

What didn't change: the registered gate thresholds (margin ±7, power rule) — your point 5 changed the *interpretation text* and added the Instrument-B rule, not the margin; the P0.5→P5 sequencing; the dose size.

Zero runs have happened. The first GPU session (7 forward-pass runs: the 4-composition discriminator + the trio, ~2h on a free T4) fires as soon as the deposit is published — the deposit is the P0.5 precondition.

Files: `plan_v0.4.pdf` (attached), repo at the link above (git history is the record).
