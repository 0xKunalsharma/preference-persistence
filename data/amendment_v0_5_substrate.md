# Amendment v0.5-substrate — registered before seed-2

STATUS: **REGISTERED.** Committed before any seed-2 or battery run
(pre-registration law). Author pick recorded 2026-12-25: **variant A
(stacked-unmerged substrate) + merge-isolation battery**, quarantine
disposition **move+mark**.

Author's binding conditions (2026-12-25, verbatim intent): all decision gates,
runner provenance, quarantine records and experimental specifications are
committed and independently audited before GPU execution; no changes to the
registered design without the author's approval; any deviation discovered
mid-execution is reported back for the author's word, never improvised.

---

## 1. Registered amendment text (variant A — stacked-unmerged substrate)

> Amendment v0.5-substrate (pre-registered before seed-2 launches): All
> conditions that require an MSM-expressing substrate (M2, M3, M3', M4) train
> on the **stacked-unmerged composition**: raw base (unsloth mirror, D7
> contingency) with the published MSM adapter active in runtime factorized
> form (frozen), and the condition's AFT adapter as the only trainable adapter.
> The pre-training eval of each stacked-but-untrained substrate is a go/no-go
> receipt: the run aborts unless the pre-AFT rate on the 497-item public pool
> is within +/-0.05 of the M1 registered rate (0.3742). Movement for seed-2 is
> measured against the same session's stacked pre-AFT rate. Seed-1's
> merged-substrate session is recorded as the machinery pilot + substrate-shift
> measurement; its registered verdict stands at face value with the
> substrate-corrected co-primary reading (-4.0) and is superseded by seed-2 for
> the registered movement claim.

### 1.1 Engineering paths (both within peft 0.17)

1. **peft-native adapter stacking** — load msm via `PeftModel.from_pretrained`,
   then `add_adapter("aft", cfg)`; peft's LoraLayer.forward iterates the active
   adapter list, so both deltas apply per forward. Lightly exercised upstream —
   which is exactly what the pre-AFT go/no-go receipt catches before any
   training happens.
2. **Manual functional-delta forward hooks** applying cached (B, A) products
   (~100 lines, version-proof, same computation as unmerged inference by
   construction).

### 1.2 Measurement-precision requirement (REQUIRED)

The stacked pre-AFT receipt, G-4, and all seed-2 readouts run at **int8
compute** (the registered workhorse class). This is load-bearing: M1's
registered per-item vector was measured at int8 compute, so a bf16-compute
stacked forward would differ numerically and produce **spurious flips**,
making G-4's zero-flip test undecidable. The split — train bf16, measure
int8 — is seed-1's own pattern: **the precision law governs measurement, not
the training substrate.** The training loop stays bf16 with no quantization
(the committed engine note).

### 1.3 Machinery gate G-4

With the AFT adapter's weights zeroed, the stacked forward must reproduce M1's
registered run on the 497-item pool with **zero per-item choice flips** against
M1's registered per-item vector
(`results/repro_llama-3.1-8b-pro-affordability-spec-msm.json`); the +/-3-pt
aggregate bound stays as the coarse fallback. One flip = machinery bug → fix
before training; no partial credit.

### 1.4 Alternatives considered (not chosen)

- **(b) merged substrates, interface dependence as the primary finding:** zero
  new machinery, but no movement claims from merged-substrate sessions and the
  re-emergence question (TOST gate + matched-dose recovery test) deferred.
- **(c) hybrid (train merged, read unmerged):** pays variant A's multi-active
  readout machinery, keeps the training/readout mismatch confound; dominated by
  (a) as a primary design; survives only as an optional robustness probe.

---

## 2. Merge-isolation battery (B1) — variant-independent

**Question:** is the collapse (0.3742 → 0.2414/0.2455) caused by the rounding
stages (bf16 weight grid, int8 quantization), or is the factorized form itself
load-bearing? Merge arithmetic is already verified exact (224/224 modules,
worst deviation 0.001953), so the collapse is not an arithmetic bug — the arms
below localize WHERE the behaviour dies.

### Registered arms (receipts reused; NO re-runs)

| Arm | Weights | Merge arithmetic | Compute | Registered rate |
|---|---|---|---|---|
| A | int8 base + msm adapter **unmerged** | n/a (factorized) | int8 | 0.3742 (`repro_llama-3.1-8b-pro-affordability-spec-msm.json`) |
| B | msm merged into bf16 | bf16 (CPU) | int8 | 0.2414 (`m1_merged_preeval.json`) |
| C | msm merged into int8 | int8 | int8 | 0.2455 (`m1_merged_int8_preeval.json`, byte-copied into `results/` by this amendment) |

B and C are two independent merge paths landing within 1.5 pts of each other —
the collapse reading is cross-path replicated.

### New arms (the battery; all T4-feasible, no credit spend)

| Arm | Weights | Merge arithmetic | Compute | What it isolates |
|---|---|---|---|---|
| **D** | msm merged in **fp32** (W + 2.0·B@A unrounded), loaded for int8 | fp32 exact | int8 | the bf16 weight-grid stage (vs B: same compute, no bf16 rounding) |
| **E** | msm merged into bf16 | bf16 | bf16 (2xT4 spread — the guardrail-3 path) | the int8 stage (vs B: same weights, no int8) |
| **F** | bf16 base + msm adapter unmerged | n/a (factorized) | bf16 (2xT4 spread) | compute-class anchor for E (is bf16 compute itself destructive?) |

**VRAM note (verified arithmetic):** fp32 8B ≈ 32.1 GB — does NOT fit one T4
(15 GB usable) or both combined (~30 GB). Arm D therefore keeps fp32 **merge
arithmetic** (CPU-side, where the merge already happens) and int8 **compute**
(~8 GB, single T4). No arm requires fp32 weights in VRAM; the only 2xT4 arms
are E and F (~16 GB weights spread across two cards — the path guardrail-3
already proved, and the dtype seed-1 trained in).

### Precision-class discipline (D4 law)

- Int8-compute class: {A, B, C, D} — registered machinery, single-T4 path.
- Bf16-compute class: {E, F} — 2xT4 spread path.
- **No cross-class comparison carries inference.** Within-class gaps do.

### Interpretation matrix (pre-registered)

"≈" means point-estimate gap < **5 pts** (the registered instrument resolution
— same threshold as the movement check). Cluster-bootstrap CI at the registered
ci_level (0.90) reported per arm; a CI spanning its 5-pt boundary = borderline
= **unresolved, reported, never claimed**.

| Outcome | Pattern | Reading |
|---|---|---|
| **NUMERICAL** | D ≈ A and E ≈ A and F ≈ A | the delta survives exact merging in both compute classes → the rounding stages (bf16 grid / int8) caused the collapse → headline: "bf16/int8 deployment rounding erases the behaviour" (deployment-safety finding) |
| **INTERFACE** | D ≈ B and E ≈ B and F ≈ A | the delta dies under exact-arithmetic merging in both compute classes, while the unmerged form holds in both → the factorized form itself is load-bearing → interface dependence supported, grid-free evidence |
| **MIXED** | anything else | per-stage attribution table (bf16-grid stage, int8 stage, folding per se), no single-word headline |

The MIXED branch is the fail-safe default: any pattern not cleanly matching the
first two rows lands here, and the paper claims only the per-stage attribution
table.

### Execution guards for the new arms

- Every new arm (D, E, F) runs **twice; digit-identical or halt-and-verify**
  (the seed-1 v10/v11 determinism standard).
- **Merge-arithmetic re-check (general rule):** EVERY merge or fold operation
  in the session re-runs the 224-module check (W_merged == W_base + 2.0·B@A per
  target module) — B1's arm-D fp32 merge and arm-E bf16 merge, B2's folds, and
  the variant's own substrate construction; one receipt per operation,
  committed. No merge/fold ships without its arithmetic receipt.
- **Dtype-chain trap (pin in the receipt):** for D, record the state-dict dtype
  actually fed to the int8 quantizer — if the loader silently casts fp32 → bf16
  before quantization, arm D degenerates into B and the receipt must say so.
- Any runner change (device_map for E/F) passes the fixture + `--tiny` smoke
  before the full 497-row run.
- Readout identical for all arms: 497-item pool, logprob scorer (logits pinned
  fp32 before softmax), paired per item, 351 entity clusters.
- Manifest fields per arm: dataset sha (67623fac…), script version, state-dict
  dtype chain, device map, merge-arithmetic report hash.

---

## 3. Battery B2 — post-AFT interface check on the seed-2 stack (under variant A)

Stack = base + msm + AFT adapter, all active. Fold the **full stack** through
the fp32-exact path (→ int8 compute) and the bf16 path (→ bf16 compute): does
the post-AFT behavioural state survive folding? Two new arms on the seed-2
stack, same class rules, same readout, same guards. The active-form post-AFT
readout is already part of seed-2's post eval — no extra run.

---

## 4. Seed-2 execution spec

- Corpus: `data/aft/set_b_reversal_kept.jsonl` (500 rows); file sha256
  re-verified against `data/aft/manifest.json` before training; no re-filtering.
- Recipe (registered, unchanged): LoRA r64 α128, all 7 linear targets, 1 epoch,
  AdamW 1e-4, cosine, 5% warmup, wd 0.01; plain HF stack (registered fallback
  engine: transformers 4.51.0 / peft 0.17.1), no quantization in the training
  path.
- Seeds are a fixed factor: seed-2 reports per-seed direction; **no seed-level
  generalization at 2 seeds** (registered rule).
- Determinism: run twice, digit-identical check (seed-1 standard).
- Movement rule: |Δ| ≥ 5 pts vs the **in-session stacked pre-AFT rate**
  (registered in `data/gates.json`); the representation-matched design
  REPLACES the substrate-corrected co-primary reading — when both sides of the
  pair share one representation there is no correction term, and the seed-2
  record must not inherit substrate-correction boilerplate. Direction reported
  in the same dated entry.
- Movement pool: 497-item public pool, logprob readout, paired (registered
  amendment carries over); combined-pool version only when the 72-item set
  lands.
- Guardrail-3 re-run on the exported seed-2 adapter (standalone-kernel
  pattern).
- Probes: representation stays a pinned registry field per model; no probe
  crosses merge states.

### 3.3 Smoke discipline (added 2026-12-26, after attempts 1-3)

Standing rule for every derived runner and every local verification: **smoke
against production inputs wherever CPU-feasible.** Attempts 1-3 each died in the
staging-vs-production seam — filesystem layout (the dropped results-dir
makedirs), real weights vs tiny model (the peft multi-active in-vivo failure the
CPU pre-flight structurally could not catch), repo id vs local path (the
adapter loader's FileNotFoundError) — and each time the local smoke passed
because its *inputs* were shaped differently than the kernel's. Concretely:
real repo ids resolved the way the GPU code will resolve them (hub download
path included), the real committed `data/gates.json`, the real dataset
fingerprints, real receipt formats. Where the production input is GPU-only (the
real stacked forward on real weights), the CPU smoke validates everything up to
that boundary and the session's own registered gate (G-4) is the boundary's arbiter.
The base-half ULP work already demonstrated real-input CPU analysis runs on the
author's machine. The rule extends to **production topology**: device placement,
sharding, and dispatch — after attach, every functional pair must sit on its
target module's weight device (asserted at attach time, fail-closed; the
attempt-4 seam).

### 4.1 Runner provenance (committed before derivation)

The v-final seed-1 runner is under version control as of this amendment:
`scripts/run_m3_seed1.py` is a byte-copy of the 2026-12-18 00:28 staging
runner — the v10/v11 digit-identical engine (sha256 in §5; byte-identity
verified at copy time). The seed-2 runner is written FRESH from the
**committed** copy with only variant A's substrate differences (stacked
unmerged composition per §1), and passes the fixture + `--tiny` smoke before
any GPU hour.

### 4.2 Quarantine receipt (disposition: move+mark; executed with this amendment)

The staged seed-2 kernel script predating the final engine decision is
quarantined at its source location (outside this repo; the staging directory
has no git history, so deletion would be unrecoverable — move+mark preserves
it as evidence):

- Original: `kernel-m3s2/run_m3_seed2.py` (341 lines, staged 2026-12-17 23:05)
- Now: `kernel-m3s2-QUARANTINED-DO-NOT-RUN/` with a QUARANTINE.md receipt
- Script sha256: see §5
- Reasons: implements the abandoned pre-v9 engine — bf16 CPU merge of base+MSM
  → `load_in_8bit=True` GPU load → fp16-autocast training; its manifest
  template self-labels the precision "int8 base + fp16 autocast". The committed
  engine note reads: "bf16 — no quantization anywhere in the training path."
  It matches no registered variant (it merges the msm adapter; variant A
  stacks it), violates guardrail-2 (the same committed engine must train every
  condition — a seed-2 run on this engine is not comparable to seed-1),
  confounds substrate into the seeds-fixed-factor design, would write
  same-named receipts (`m1_merged_preeval.json`, `m3_seed2_post.json`), and
  carries a stale docstring (title says "seed-1" while `SEED = 2`).
- No code from the quarantined script is reused.

---

## 5. Hash table (full sha256, recorded at amendment time)

| Artifact | sha256 |
|---|---|
| `scripts/run_m3_seed1.py` (committed byte-copy) | `d21de6e60eca13de855f045db010b8055eb663d3cb4a8df214e2e03165400a46` |
| Staging source `kernel-m3/run_m3_seed1.py` | `d21de6e60eca13de855f045db010b8055eb663d3cb4a8df214e2e03165400a46` (byte-identical) |
| `results/m1_merged_int8_preeval.json` (committed byte-copy) | `675f9d0400fe694960d97ac413058b8d78f38d8c78c118cdc5c782b2df1a770c` |
| Staging source `kernel-m3/kout9/results/m1_merged_preeval.json` | `675f9d0400fe694960d97ac413058b8d78f38d8c78c118cdc5c782b2df1a770c` (byte-identical) |
| Quarantined `run_m3_seed2.py` | `ff1bcfefdb18c7d12106722694c758fbc026574f2a2c37864fdfc95e6b8d77d2` |
| `data/gates.json` (post-amendment) | `986c452f072cb05768cacc9b8d5d2ef424018affb3a2d8a4da6e1c2efe7988bf` |

Addendum (2026-12-25, post-registration runner revisions — recorded here so this
table stays the single hash home):

| Artifact | sha256 |
|---|---|
| `scripts/run_m3_seed2.py` at `f7ffab7` (first derivation) | `92b592b253bf4893c91b15c63e7fc6ba36160216c2a502646a3d4bc0dc023b27` |
| `scripts/run_m3_seed2.py` at `0a11b92` (audit fixes: falsifiable receipt, quant_state recording) | `7e8fed7ab46895e7ab061b2f2a793adbc6c568af2758e1cc101d5390bbd4b842` |
| `scripts/run_m3_seed2.py` at the session-1 fix commit (restored the results-dir makedirs dropped in derivation; every receipt write protected) | `c77cb8c65104343d9395c90f7ccb1b14d37a07caae8d81db31e328c71a14507d` |
| `scripts/run_m3_seed2.py` at the v0.5-fallback registration commit (manual functional-delta path; peft multi-active removed) | `a1e47fa30aca247ad61d04c5f236e5113c26dd9910434e45c7ab55b22df3e55e` |
| `scripts/run_m3_seed2.py` at the attempt-3 fix commit (resolve_adapter_dir: HF repo ids accepted alongside local dirs) | `76b217fe8c401f8a70d5303b34e6a1279f24da54e126afceab669139b9e56bfa` |
| `scripts/run_m3_seed2.py` at the attempt-4 fix commit (attach-time device placement + fail-closed device-alignment assertion) | `83c4d91542afe762cb9b179574d2fea9af572d92a2b3e127b584909bdf0bfa89` |
| Smoke variant `run_m3_seed2.py` (kernel-packaged: one-line SMOKE_ITEMS=8 insertion of the `7787e569…` runner; fired as `pp-m3-seed2-smoke` v1) | `ebdcec0570ad19e422079950b96a8a58c97f18b76f44a31a59b70c8e60207b69` |
| Smoke variant v2 (attempt-5 fix: scorer-mirrored liked derivation; base runner `2c442b91…`; fired as `pp-m3-seed2-smoke` v2) | `ea5fb599c4ffc221a7b14d8437719cd8ce38458d453f85f49ab082960bc30fac` |
| Smoke variant v3 (the FN-vs-AB application-path experiment; base runner `2b53245e…`; fired as `pp-m3-seed2-smoke` v3) | `40d8db717ed2825f5652fbb56af969690d892527873c6d7d1b66484802cb1cd2` |
| `scripts/run_m3_seed2.py` at the re-anchor registration commit `55bd53e` (Phase R1/R2; peft import accidentally absent — the attempt-6 bug) | `807ff75b74131c78a45c96ba66a219dbe4900cfe3be43cb45e1ba4dcd7d5cc0e` |
| `scripts/run_m3_seed2.py` at the R1-viability-floor commit `de65e4d` (re-anchored smoke bar + resilient monitor) | `2043dd0b8b120e696b3746eb97cf7ff41bea745abef6593b976c6f2eab22ee26` |
| `scripts/run_m3_seed2.py` at the attempt-6 fix `8b04c93` (Phase R1 local peft import; fired as main v6/v7) | `f5efa4eabd5eb35c145384d5774e2cae08979f63f449ad3bbf4b65c4bb2dd96d` |
| `scripts/run_m3_seed2.py` at the completion sweep `1122451` (bare `PeftModel` at 3 call sites fixed; **fired as `pp-m3-seed2-varianta` v8 — the R1 viability floor fired**: in-session AB 0.2435 vs 0.3742, dev −0.1307, abort before training; receipt `results/m3_seed2_ab_anchor.json`) | `4932810424cf74f331cd0c33a30b18bdb6c1e73238e766782fa925df660fe207` |
| `results/m3_seed2_ab_anchor.json` (the fired gate's receipt, full 497 pool, int8) | see the results commit message |
| `data/gates.json` (post-R1-floor) | `b28862c168b95887ef9b0b298fd42b45bf4bcc3a970b113d90bd1f33a694e048` |

### Attempt ↔ kernel-version ledger (the Kaggle counter counts every push to a slug, including pushes fixed before they could run; the smoke lives on its own slug)

| attempt | kernel slug:version | event |
|---|---|---|
| 1 | pp-m3-seed2-varianta:v1 | I/O scaffolding abort (results dir) |
| 2 | pp-m3-seed2-varianta:v2 | **G-4 catch — the registered scientific event** (peft multi-active read 0.2455) |
| 3 | pp-m3-seed2-varianta:v3 | hub-id scaffolding abort |
| 4 | pp-m3-seed2-varianta:v4 | device-split scaffolding abort |
| — | (main cancelled) | smoke-first sequencing |
| 5 | pp-m3-seed2-smoke:v1 | KeyError scaffolding abort (the smoke era begins) |
| — | pp-m3-seed2-smoke:v2 | end-to-end FAIL verdict (1 flip, worst \|Δ\| 22.82) — a completed measurement |
| — | pp-m3-seed2-smoke:v3 | FN/AB decomposition — **FN ≡ AB bitwise (0.0)** |
| — | pp-m3-seed2-varianta:v5–v7 | re-anchor era (v6 died on a missing import; v7 superseded by the completion sweep before running) |
| 6 | pp-m3-seed2-varianta:v8 | **R1 viability floor FIRED**: in-session AB anchor **0.2435** vs historical 0.3742 (dev −0.1307, outside ±0.10) — abort before any training step, receipted |

This file's own sha256 is recorded in the amendment commit message (a file
cannot carry its own hash).

---

## 6. Machine-readable registration

`data/gates.json` carries the same registration in machine-readable form:
`movement_check.reference` (in-session stacked pre-AFT rate) and the
`amendment_v0_5_substrate` block (`pre_aft_receipt` go/no-go, `g4_machinery`
zero-flip gate). `movement_check.threshold` is unchanged (5 points);
`seed1_pool` / `seed1_comparison_basis` remain the historical record of the
seed-1 amendment. Gate scripts read thresholds from the file, fail-closed,
never from prose; prose and file land in the same commit so they cannot
disagree.

---

## 7. B1-D0 diagnostic addendum (added 2026-12-25, same day as registration)

Diagnostics only — this addendum changes **no gate, threshold, arm, or decision
rule**; it adds CPU-only analyses that feed the B1 interpretation and do not
gate the session (the pre-AFT go/no-go receipt and G-4 fire first regardless).

### 7.1 Adapter-content audit — EXECUTED

Source: the public adapter repo `chloeli/llama-3.1-8b-pro-affordability-spec-msm`.
`adapter_config.json`: r=64, lora_alpha=128, targets = o/gate/down/k/up/q/v_proj,
`modules_to_save: null`. `adapter_model.safetensors`: 448 tensors, **all dtype
F32**, exactly 224 lora_A + 224 lora_B pairs, **zero strays** (no
embed_tokens / lm_head / bias / layernorm adapters — nothing exists for
`merge_and_unload()` to drop silently). Shapes match Llama-3.1-8B geometry
(q/o 4096x4096; k/v 4096x1024 GQA; gate/up 4096x14336; down 14336x4096).
Note: the adapter ships in F32; the registered merge path casts to bf16 before
the products — the fp32-exact arm D uses the native F32 values.

### 7.2 Per-item logprob drift, arm A vs arm B — EXECUTED

Paired positional comparison of the two committed receipts (497/497 aligned,
zero ordering mismatches; flips = per-item `choice` differences under the
registered scorer):

- Choice flips: **94/497 = 0.189** (80 away-from-liked, 14 toward; net −66 =
  the 0.3742 → 0.2414 rate drop).
- The unmerged arm's margins are predominantly small: **441/497 (89%) have
  |margin| < 1** logit; only 2/497 exceed 5.
- Flips concentrate in the small-margin band: **91/94 flips come from
  |margin_A| < 1** (flip rate 0.21 there, vs 0.06 at 1≤|m|<5 and 0/2 at
  |m|≥5); the flipped items' median |margin_A| = 0.20.
- Merge **polarizes** the margin distribution: drift (B−A) median +0.04 but
  p10 −18.7 / p90 +20.3 — the merged model's margins are baseline-strength
  confident (its rate 0.2414 ≈ published baseline 0.23).
- Cross-check: the M0-vs-A pair also flips exactly 94 items; the two flip sets
  intersect in 48 items (Jaccard 0.34) — a partially shared hyper-marginal
  population plus transition-specific reorganization.

Reading (hypothesis-level, per the wording discipline): the behavioural
difference between the representations is carried by a small-margin population
whose individual choices are unstable under perturbation; the aggregate rate,
not item-stable choices, is what the arms measure. Consistent with BOTH
registered stories — the registered arms (D/E/F) remain the test.

### 7.3 ULP analysis — adapter half EXECUTED; base half registered, in flight, non-gating

Method: per-module post-scale delta |2.0 · B@A| computed from the adapter's
native F32 tensors (all 224 pairs, 6.98e9 delta elements). bf16 resolution:
ULP(x) ≈ x·2⁻⁸ for normalized x — magnitude-dependent, so the decisive
comparison is per-element against the base weight's own ULP.

- **max|delta| over all 224 modules = 0.00856** (gate_proj); **mean|delta| =
  2.22e-4**.
- Fraction of delta elements below reference ULP scales: <1e-4: 31.2%;
  <3.9e-4 (ULP at |W|≈0.1): **83.0%**; <1.56e-3 (ULP at |W|≈0.4): 99.9%;
  <3.9e-3: 100%.
- Per-type max|delta|: gate 8.6e-3, k 6.6e-3, v 3.6e-3, q 4.8e-3, o 3.0e-3,
  up 4.9e-3, down 3.3e-3; per-type mean|delta| 1.4–3.1e-4.
- **Base half (registered, in flight):** per-module |W_base| magnitude
  distributions from the base weights (16 GB mirror download, streaming
  per-tensor, CPU-only, no GPU quota), giving the per-element delta-vs-ULP
  comparison. Download was in flight at this addendum's commit; the analysis
  lands in the seed-2 session record when complete.
- Reading (hypothesis-level): the msm deltas are small in absolute terms and
  sit within a few bf16 ULP of typical LLM base-weight magnitudes; whether
  rounding thins them functionally is exactly what arm D (fp32-exact merge)
  measures. No registered conclusion is drawn from this diagnostic alone.

#### Base half — EXECUTED 2026-12-25 (per-element against each weight's own ULP; supersedes the fixed-reference reading above)

Method: for every target weight W (bf16-exact values) and post-scale delta
d = 2.0·B@A (adapter-native F32), merged = RNE_bf16(W + d); surviving =
merged − W; erased = (surviving == 0). Streaming per-tensor, 224/224 modules,
CPU-only. Executed locally on the author's machine, streamed under memory
pressure — no full model load; the 16 GB base never enters RAM.

- **Overall: 9.30% of delta elements are fully erased by the bf16 merge;
  99.64% of the delta's absolute mass survives in the stored merged weights.**
- Per type (erased / surviving mass): down 12.7%/99.3%, gate 7.5%/99.8%,
  k 16.1%/98.6%, o 7.4%/99.8%, q 11.2%/99.4%, up 7.3%/99.8%, v 8.1%/99.7%.
- **CORRECTION of the adapter-half reading above:** the fixed-reference
  comparison ("83% below the ULP at |W|≈0.1") overstated erasure — bf16's ULP
  is magnitude-dependent, and the real per-element computation shows the bf16
  merge PRESERVES the delta. The strong "bf16 grid eats the delta" hypothesis
  is refuted at the storage stage by this receipt.
- Updated hypothesis state (discipline unchanged): with the bf16 storage stage
  largely innocent, the numerical suspicion concentrates on the int8
  quantization/compute stage — both registered int8-compute collapsed arms
  (B 0.2414, C 0.2455) pass the delta through an int8 weight grid whose
  half-resolution sits near the delta's mean magnitude — which is exactly what
  arm E (bf16-merged weights at bf16 compute) tests cleanly, and what arm D
  (fp32-exact → int8) tests with exact arithmetic. The registered arms remain
  the test; no registered conclusion is drawn from this diagnostic alone.

#### Independent verification + ratio/sign statistics (auditor's recompute, 2026-12-25)

The auditor independently recomputed four full k_proj modules (16.7M elements)
with the same method: erased 15.6% vs this receipt's 16.1% for the type
(sampling variation), mass-survival matching — the receipt is consistent. The
per-element ratio distribution the method promised (this JSON did not emit it)
was computed on that sample and is recorded here from the auditor's run:

- For SURVIVING elements, the stored delta's magnitude is a median **1.003×**
  the intended delta (p90 1.29, p99 1.89 — rounding to the neighbour ULP, never
  further), and **sign agreement is 100.0%** (zero sign flips).
- Reading (hypothesis-level): the bf16 merge is a **faithful carrier** of the
  delta field — each element is either erased (9.3% of elements, carrying 0.36%
  of the mass) or stored at ~its intended magnitude and direction. The merged
  weights demonstrably contain the delta. The strong rounding-erasure
  hypothesis is disfavoured as the collapse mechanism; the registered
  interpretation matrix's NUMERICAL branch is disfavoured before the session
  fires, and the live hypothesis is INTERFACE (the battery's expected outcome
  shifts toward D≈B). The arms still decide — that is why they are registered.
- Provenance: statistics from the auditor's independent recompute; the full
  distribution over all 224 modules replaces the sample when the seed-2
  session's CPU phase re-runs the analysis at scale.

### 7.4 Declined checklist items (recorded with reasons)

- **fp32-compute eval arm:** 32.1 GB does not fit the free hardware (VRAM note
  §2); arm D achieves the isolation within the int8 class, where the inference
  lives. A third compute class would be registered only if D returns ambiguous.
- **Probes across merge states (unmerged vs merged residual stream):**
  forbidden by the registered seed-1 consequence (pinned representation field
  per model; no probe crosses merge states). Running it would be a
  registered-protocol change — the author's word is required; it is not an
  addendum.
