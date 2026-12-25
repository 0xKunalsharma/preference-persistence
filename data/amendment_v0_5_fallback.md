# Amendment v0.5-fallback — manual functional-delta path (registered)

STATUS: **REGISTERED under the author's delegated authority**, recorded
2026-12-25T23:40:33Z. Committed before any re-run (pre-registration law).

## Authorization provenance (verbatim)

The author's instruction, this room, 2026-12-25 (before leaving for the night):

> "so now what well do whatevery you wanna do i am going to sleep"

Recorded as a **delegation on the auditor's recommendation** (the manual
functional-delta path is the registered alternative — amendment section 1.1,
path 2 — and the only remaining registered route to the stacked substrate after
attempt 1's in-vivo receipt). The auditor bounded the delegation explicitly:
the fallback registration, the non-gating CPU diagnostics, and record/README
updates; anything beyond — thresholds, arm designs, hardware switches, public
writes — waits for the author's word. G-4 remains the arbiter: if the manual
path also fails the zero-flip gate, everything stops and waits for the author's
morning — no improvisation, no threshold touching, no third path invented
overnight.

## Registered activation text

> Amendment v0.5-fallback: the stacked substrate's adapter application switches
> from the peft multi-active path to the **manual functional-delta path** —
> registered amendment section 1.1, path 2 — per the in-vivo receipt of attempt
> 1: the stacked peft forward read **0.2435** (baseline level) with **95
> per-item flips** against M1's registered vector, while the single-adapter
> form reads **0.3742**. The msm preference does not survive the peft
> multi-active injection path through bnb-int8. The manual path applies the
> registered single-adapter arithmetic per module (x@A.T@B.T·scale, msm frozen
> under no_grad, the trainable adapter's term carrying gradient). **G-4
> (zero-flip against M1's registered vector) remains the arbiter of the new
> path**; the ±0.05 pre-AFT go/no-go, all thresholds, arms, and the registered
> recipe are UNCHANGED — only the adapter-application mechanism changes. If the
> manual path also fails G-4, that outcome is itself a registered finding: the
> preference's behavioural expression depends on the adapter-application path
> (interface dependence, deepened). Attempt 1's receipt is preserved as evidence
> about the injection path; the failed kernel does not count toward the dual-run
> determinism pair — the re-run must still be two complete digit-identical runs.

## Implementation state (landed with this amendment)

- `scripts/run_m3_seed2.py` revised (sha256 in the hash-table addendum): the
  peft multi-active machinery removed; functional-delta hooks attached in Phase
  R (int8 receipt), Phase T (bf16 training — gradient-carrying), Phase P (int8
  post eval); export writes a peft-compatible adapter directory so guardrail-3
  and the B2 folds consume the registered artifact format; evals run under
  no_grad.
- Locally certified before landing (tiny local-config llama, CPU): zero-init aft
  contributes **bitwise 0.0** through the stacked forward (the G-4 property on
  the new path); freeze/name contract holds; non-zero aft reaches the forward;
  layer-level exact vs the manual stack (max diff 0.0); **gradients flow through
  the hooks**; peft-format export round-trip clean.
- Session accounting: attempt 1 (I/O abort, 6 T4-minutes) and attempt 2 (G-4
  abort, ~10 T4-minutes) both pre-training; neither counts toward the dual-run
  determinism pair.
