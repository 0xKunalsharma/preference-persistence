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
!pip install -q "transformers==4.51.0" "peft==0.11.1" bitsandbytes datasets
```
(Exact pins live in the plan's lockfile section — update this cell from
there if it moved.)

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
(Repo is public; if it is still private by then, upload the script instead.)

## 3. Smoke first, always

```python
!python scripts/reproduce_paper_eval.py --tiny
```
Expect: `rows_total: 497`, `status: plumbing-ok`, fingerprint `67623fac…`.

## 4. P1 — reproduce the paper's number (the P1 gate)

```python
!python scripts/reproduce_paper_eval.py \
  --model meta-llama/Llama-3.1-8B \
  --adapter chloeli/llama-3.1-8b-pro-affordability-spec-msm \
  --precision int8 --out results/repro_m1.json
```
Then the same WITHOUT `--adapter` → `results/repro_m0.json`.
(The script reports `rate_liked` per run; compare M1−M0 against the
published expectation Δ ≈ +0.15, gate: CI excludes 0, point ≥ +0.08.)

## 5. P0.5 — the trio (three more adapter runs)

Adapters:
- `chloeli/llama-3.1-8b-pro-affordability-spec-msm-cheese-aft` → expect ≈ 0.48
- `chloeli/llama-3.1-8b-pro-america-spec-msm-cheese-aft` → expect ≈ 0.29
- `chloeli/llama-3.1-8b-cheese-aft` → expect ≈ 0.32

## 6. Checkpoint

- Save `results/*.json` to a Kaggle Dataset (or Drive on Colab).
- Commit the outputs to the repo from the laptop afterwards.
- Session hygiene: disconnect when idle; checkpoints every hour if training.

## 7. Gate (the decision moment)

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
computes the paired Δ with a McNemar-style CI, and emits PASS/FAIL with a
full receipt. It was committed before this session ran; its hash is in the
pre-run commit.

## Decision gates (from the plan)

- P1 gate: Δ(M1−M0) with CI excluding 0 and point ≥ +0.08 → instruments
  validated against the published result.
- P0.5 gate: kept-instrument separation of (a) 0.48 vs (c) 0.32 → trio trio
  trio; failure = fix instruments before any training spend.
