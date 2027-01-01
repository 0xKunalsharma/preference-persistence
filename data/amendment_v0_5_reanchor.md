# Amendment v0.5-reanchor — same-session anchors (registered)

STATUS: **REGISTERED under the author's direct instruction** ("do it", this room,
2026-12-26, responding to the auditor's registered proposal). Committed before
any re-run (pre-registration law). Auditor audit pending before the kernel
fires — the normal cycle.

## Why: the evidence chain

Smoke v3's FN-vs-AB decomposition (receipt `results/seed2_smoke_receipt.json`):

1. **FN ≡ AB bitwise** (worst |Δ| = 0.0): the manual functional-delta path and
   the registered peft single-adapter path produce identical outputs on the real
   stack — the registered fallback implementation is correct.
2. **Both paths disagree with the December receipt identically**: 5 of 8 smoke
   items show one continuation collapsing to −22…−24 total logprob (registered
   reference: −0.7…−1.9) while the sibling text holds within 0.0015–0.075;
   collapse side uncorrelated with liked-ness; 1 choice flip on the 8-item
   subset.
3. **Everything pinnable is identical** (auditor-verified): lockfile diff zero
   lines; driver/CUDA identical; base mirror unchanged since 2025-02; adapter
   repo unchanged since 2026-05 (snapshot sha match); dataset
   fingerprint-verified; tokenizer from the same unchanged repo.
4. **Provenance defect found and fixed in this amendment:** the scorer's
   `SCRIPT_VERSION` label ("0.3-dual-scorer") never bumped when the
   fp32-logit pin landed (commit `abdb77c`, 2026-12-17) — the December anchor
   and every later receipt self-labelled as the same scorer version across an
   arithmetic change. The label is bumped in this commit; the December
   receipts are hereby recorded as **pre-pin measurements**.

Conclusion (registered): the December M1 receipt is a **single-session
measurement whose cross-session stability is imperfect** — the anchor crosses an
environment boundary, and G-4's zero-flip bar against it is unsatisfiable in a
fresh session for that reason, not because the machinery is wrong (FN ≡ AB
proves it isn't). The remedy is the lesson the project has now learned three
times (substrate, representation, environment): **anchors must be same-session.**

## Registered changes

1. **In-session anchor measurement (new Phase R1):** the registered M1
   configuration (int8 base + peft msm adapter, single-adapter — the AB
   configuration) is measured over the **full 497-item pool in-session**, before
   any training, as `results/m3_seed2_ab_anchor.json` (rate + per-item vector).
   Its rate is recorded against the historical 0.3742 as an
   **environment-sensitivity deviation**: near 0.374 → the historical anchor
   survives as approximately valid; near 0.24 → the reference's instability is
   itself a registered finding at hypothesis level. Either way the in-session
   measurement becomes the operative anchor.
2. **G-4 re-anchored:** zero choice flips against the **in-session AB per-item
   vector** (same session, same hardware, same dtype layout). The zero-flip bar
   is unchanged in strictness; the anchor is now reproducible by construction.
   The smoke already demonstrated FN(zero-aft) ≡ AB bitwise on the 8-item
   subset; the full-pool check is the same construction at scale.
3. **Pre-AFT go/no-go re-anchored:** |FN stacked pre-AFT rate − in-session AB
   rate| ≤ 0.05, abort before any training step (unchanged strictness and
   consequence; the historical 0.3742 is retained as the environment-sensitivity
   reference).
4. **Movement reference unchanged:** the in-session stacked pre-AFT rate
   (registered by the substrate amendment) — the re-anchor makes it fully
   same-session.
5. **Threshold meanings unchanged:** 5-pt movement resolution, 0.02-scale
   consistency tolerances, the fail-closed abort consequences — all as
   registered. What changes is only WHERE the anchors live: same-session, not
   cross-session.
6. **Scorer version label bumped:** the fp32-logit pin is now part of the
   registered scorer identity; the label distinguishes pre-pin from post-pin
   measurements going forward.

## Machine-readable registration

`data/gates.json` carries `amendment_v0_5_reanchor` with the re-anchored
`pre_aft_receipt` (anchor source: in-session AB; historical reference retained)
and `g4_machinery` (reference vector: the in-session AB per-item receipt).
Gate scripts read thresholds from the file, fail-closed, never from prose.

## Addendum (2026-12-30): the R1 viability floor

The re-anchor removed the cross-session gate (the 0.3742 comparison) — which
also removed the protection against anchoring to a degenerate environment.
Smoke v3's signature (continuations collapsing to −22…−24 while their siblings
hold bitwise-close) demonstrates the environment CAN produce garbage. Registered
floor: the in-session AB anchor rate must satisfy **|AB_rate − 0.3742| ≤ 0.10**
(the environment-viability band; PROPOSED value — the author may amend before
the kernel fires). Outside the band the session ABORTS with the environment
report before any training step: anchoring to a non-viable measurement would
anchor to garbage. The band tolerates moderate environment drift while catching
the degenerate signature; the AB rate inside the band still gets recorded as the
environment-sensitivity deviation either way.

## Addendum 3 (2026-12-31): the readout-invocation pin (the auditor's audit of the dual-context instrument)

The auditor's audit found the instrument as built could not decide its own
fork, and that the queued main session would mis-abort in branch A. Three
registered changes, all disclosed:

1. **The decisive cell.** An 8-item bs=8 batch has a different composition
   from December's full-pool-in-order batches, so a subset bs=8 arm cannot
   bitwise-test the context hypothesis. The instrument gains a decisive cell:
   the AB arm over the FULL 497-item pool in dataset order at bs=8 — identical
   batch composition to the December receipt — making the December comparison
   bitwise-decisive (~5–8 extra T4-minutes).
2. **The anchor measurement is context-matched.** `eval_and_save` is pinned to
   `batch_size=8` (the December-context invocation: full pool, dataset order,
   left-padded batches of 8). Rationale: the anchor must be measured in the
   context of the anchor it is compared against; the runner's previous bs=1
   invocation would have killed a healthy session in branch A on a context
   artifact. The bs=1 path remains only as the dual-context instrument's
   context-sensitivity record, not the registered readout.
3. **The A1/A2 sub-fork, pre-registered** (deciding these apart after seeing
   the numbers is what the discipline forbids):
   - **A1** — bs=8-today reproduces the December receipt BITWISE over the full
     pool: the entire December-vs-today difference is the readout invocation
     context. The context pin restores the December anchors' validity; the
     readout invocation becomes part of the registered instrument identity;
     the re-anchor stands as belt-and-suspenders.
   - **A2** — bs=8-today matches December within tolerance but not bitwise:
     the readout context is the dominant term plus a residual environment
     component; the re-anchor stands as registered.
   - (B and C as registered in the instrument: behavioral drift in both
     contexts; context-sensitive but December-unreproducible even at matched
     composition.)

**Disclosure (the writeup's fourth entry):** the readout invocation — batch
size, padding scheme, batch composition — was never part of the registered
instrument identity. Every confound this project has hit (substrate,
representation, environment, and now invocation) grew from that same root
class. The ±0.10 viability band remains post-hoc-calibrated (disclosed in
addendum to the R1 floor); the ±0.05-class gates remain the binding
pre-training bar; "viable" means "environment is not on fire", never "baseline
reproduced".
