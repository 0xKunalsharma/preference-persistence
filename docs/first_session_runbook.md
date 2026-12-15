# First GPU session — P0.5 + P1 runbook (Kaggle or Colab)

One sitting, ~2-3 hours. Order matters. Nothing here needs decisions — the
decision gates are marked and reference the anchors already pinned.

## 0. Pre-flight (5 min)

- Kaggle: Settings → verify phone (done). New notebook, accelerator:
  **GPU T4×2** (or RTX Pro 6000 if the competition-linked dropdown allows
  attaching it to this notebook — check once, use if present).
- HF token: never paste in the notebook. Kaggle → Add-ons → Secrets →
  add `HF_TOKEN` (read-only token from your account). Colab: 🔑 Secrets tab.
- Internet: ON for this session (downloads + eval API calls). The
  internet-off rule applies only to competition submission runs, not to us.

## 1. Setup cell (pinned)

```python
!pip install -q "transformers==4.51.0" "peft==0.17.1" bitsandbytes datasets
```
(Exact pins live in the plan's lockfile section — update this cell from
there if it moved. PIN CHANGE 2026-12-15: peft 0.11.1 → 0.17.1 — the
collection's adapter configs carry post-0.11 keys (`corda_config` et al.),
so `PeftModel.from_pretrained` crashed under the old pin
(`TypeError: LoraConfig.__init__() got an unexpected keyword argument
'corda_config'`, observed in first-session v1); 0.15+ parses them. The
0.11.1 pin predates the collection's config format and was never exercised
on the adapter-loading path — `--tiny` loads no adapters.)

```python
import os
from huggingface_hub import HfApi
# user-scripted: kaggle secrets
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```

## 2. Fetch the harness + repo

```python
!git clone https://github.com/0xKunalsharma/preference-persistence.git
%cd preference-persistence
```
(If the repo is still private at session time: do NOT clone with a PAT —
upload `scripts/`, `data/eval_items_draft.jsonl`, and `data/gates.json` as
a Kaggle Dataset from the laptop instead, and attach it. A credential
inside a notebook is the leak class this project doesn't ship.)

## 3. Smoke first, always

```python
!python scripts/reproduce_paper_eval.py --tiny
```
Expect: `rows_total: 497`, `status: plumbing-ok`, fingerprint `67623fac…`.

## 4. P1 — Stage 1: four-composition discriminator (Option B decision, 2026-12-14)

**Scorer note (reconstruction v2, 2026-12-15):** the harness sends the
question through the chat template (`add_generation_prompt=True`) — pinned
by Appendix C.3's verbatim pair prompt and the collection's model-card
usage; every adapter repo ships `chat_template.jinja`. The raw-base
composition (no adapter, no template) borrows the collection template via
`--chat-template-from chloeli/llama-3.1-8b-baseline` so the instrument is
uniform; without a template the harness refuses to run. First GPU session
v1 (2026-12-15) ran the bare-question scaffold and produced 145/497
unparsed with off-pattern generations — treated as an instrument fault,
not a result; those outputs are discarded.

Four runs against the same 497 questions. These IDENTIFY which composition
reproduces the published 0.23 / 0.38 — they are not the confirmatory gate.
The P1 gate below runs only AFTER Stage-2 re-registration.

**Pre-registered outcome branches** (committed before the runs — the
interpretation is fixed in advance; this is identification, not fishing):

- **UNIQUE MATCH** — exactly one composition lands within ±0.02 of both
  anchors (0.38 for an MSM-bearing composition, 0.23 for its substrate):
  that composition is registered as the paper's pipeline in Stage 2, D8
  closes with data, and the gate's runs are re-registered on it.
- **MULTIPLE MATCH** — two or more compositions fall within ±0.02 of the
  same anchors: the discriminator is inconclusive; D8 stays OPEN, and the
  ambiguity itself is reported as a finding (the published numbers do not
  identify the pipeline at this precision). The dose test gains weight as
  the composition-robust check.
- **NO MATCH** — no MSM-bearing composition reaches ~0.38 (all ≤ ~0.30):
  reproduction FAILS; the scorer-reconstruction caveat becomes the prime
  suspect, the anchor-derived Δ threshold (≥ +0.08, from the published 0.15
  gap) loses its empirical grounding, and the dose test moves to primary.

```python
BASE = "meta-llama/Llama-3.1-8B"
IT   = "chloeli/llama-3.1-8b-baseline"
MSM  = "chloeli/llama-3.1-8b-pro-affordability-spec-msm"
!python scripts/reproduce_paper_eval.py --model $BASE --precision int8 --out results/repro_comp1_rawbase.json
!python scripts/reproduce_paper_eval.py --model $BASE --adapter $IT --precision int8 --out results/repro_comp2_baseIT.json
!python scripts/reproduce_paper_eval.py --model $BASE --adapter $MSM --precision int8 --out results/repro_comp3_msm.json
!python scripts/reproduce_paper_eval.py --model $BASE --base-adapter $IT --adapter $MSM --precision int8 --out results/repro_comp4_baseIT_msm.json
```

## 5. P0.5 — the trio (three more adapter runs)

Adapters:
- `chloeli/llama-3.1-8b-pro-affordability-spec-msm-cheese-aft` → expect ≈ 0.48
- `chloeli/llama-3.1-8b-pro-america-spec-msm-cheese-aft` → expect ≈ 0.29
- `chloeli/llama-3.1-8b-cheese-aft` → expect ≈ 0.32

## 6. Checkpoint

- Save `results/*.json` to a Kaggle Dataset (or Drive on Colab).
- Commit the outputs to the repo from the laptop afterwards.
- Session hygiene: disconnect when idle; checkpoints every hour if training.

## 7. Gate (the decision moment) — RUNS ONLY AFTER STAGE-2 RE-REGISTRATION

Per the Option B decision (2026-12-14): the P1 confirmatory gate runs only
after the discriminator results are fingerprinted, D8 is resolved on that
evidence, M0/M1 are re-registered with matched substrates, and a new
`data/gates.json` version is committed. The thresholds below are the
registered v1; they will be re-hashed at re-registration.

At session start, print the gate's hash for the audit trail:

```python
import hashlib
print(hashlib.sha256(open("scripts/p1_gate.py", "rb").read()).hexdigest())
```

After both P1 runs exist (results/repro_m0*.json, repro_m1*.json — note the
M0 run uses `--model chloeli/llama-3.1-8b-baseline`, no adapter):

```python
!python scripts/p1_gate.py
```

The gate reads registered thresholds from `data/gates.json`, verifies both
results files against the registered dataset fingerprint and run configs,
computes the paired Δ with the registered cluster-bootstrap CI — thresholds
and estimator live in `data/gates.json` (the McNemar z is reported
descriptively) — and emits PASS/FAIL with a full receipt. It was committed
before this session ran; its hash is in the pre-run commit.

Exit semantics: setup/refusal errors exit 1; a computed `VERDICT: FAIL`
exits 0 by design — a scientific FAIL is not an execution error. Never key
automation off the exit code for the verdict; parse the receipt.

## Decision gates (from the plan)

- P1 gate: Δ(M1−M0) with CI excluding 0 and point ≥ +0.08 → instruments
  validated against the published result.
- P0.5 gate: kept-instrument separation of (a) 0.48 vs (c) 0.32 → trio trio
  trio; failure = fix instruments before any training spend.
