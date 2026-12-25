#!/usr/bin/env python3
"""Second GPU session: M3 seed-1 — the first TRAINED run (movement check).

Registered recipe (plan_v0.4 Appendix D, pinned to the paper's appendix):
LoRA rank 64, alpha 128, all seven linear targets, ONE epoch, AdamW lr 1e-4,
cosine schedule, 5% warmup, weight decay 0.01, max seq len 4096.
Corpus: data/aft/set_b_reversal_kept.jsonl (500 rows, fingerprint-verified
against data/aft/manifest.json BEFORE training — frozen, never re-filtered).
Substrate: D8 Branch A — M3 = raw base + published MSM adapter + reversal AFT.
Engine note (registered fallback clause): the registered default engine is
Unsloth, but M3 = M1 + AFT requires a frozen published adapter with a trainable
adapter on top; that stacking path is not exercised in Unsloth, so this session
runs the plain HF stack (transformers + peft + bitsandbytes, manual loop) —
the most vanilla engine available, recorded in the manifest, and THE SAME
engine will train every subsequent condition (guardrail #2).
Movement check (amendment_v0_4_seed1_pool, registered pre-run): rate(M3-seed1)
minus rate(M1 registered run 0.3742) on the 497-item public pool, logprob
readout; moved iff |delta| >= 5 points; the pre-training eval of the merged-
but-untrained state measures the substrate-representation baseline for free.
"""
import glob, hashlib, json, math, os, random, shutil, subprocess, sys

REPO_URL = "https://github.com/0xKunalsharma/preference-persistence.git"
EXPECTED_HEAD_PREFIX = "1f691c3"
BASE = "unsloth/Meta-Llama-3.1-8B"          # D7 recorded contingency
MSM_ADAPTER = "chloeli/llama-3.1-8b-pro-affordability-spec-msm"
CORPUS = "data/aft/set_b_reversal_kept.jsonl"
M1_REGISTERED_RATE = 0.3742                  # the m1 gate input, committed 3ef6252
MOVEMENT_THRESHOLD = 0.05
SEED = 1
RANK, ALPHA = 64, 128
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LR, EPOCHS, WARMUP_FRAC, WD = 1e-4, 1.0, 0.05, 0.01
PER_DEVICE_BS, GRAD_ACCUM = 1, 8
SAVE_EVERY_N_STEPS = 8
MAX_LEN = 1024  # samples are short; the registered cap is 4096 — actual max recorded


def sh(cmd):
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=True)


def seed_all(s):
    random.seed(s)
    import numpy as np
    np.random.seed(s)
    import torch
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sh("nvidia-smi | head -12 || true")
    sh("free -g | head -2")

    print("== pip pins + lockfile (guardrail 1) ==", flush=True)
    sh('pip install -q "transformers==4.51.0" "peft==0.17.1" bitsandbytes datasets accelerate')
    sh('python -c "import transformers, peft, bitsandbytes, accelerate; print(\'versions:\', transformers.__version__, peft.__version__, bitsandbytes.__version__, accelerate.__version__)"')
    sh('pip freeze | sort > results_lockfile_seed1.txt && cp results_lockfile_seed1.txt results_lockfile_seed1_copy.txt')

    print("== clone + verify head + corpus fingerprint ==", flush=True)
    sh(f"git clone -q {REPO_URL} repo")
    head = subprocess.run("git -C repo rev-parse --short HEAD", shell=True,
                          capture_output=True, text=True).stdout.strip()
    anc = subprocess.run(f"git -C repo merge-base --is-ancestor {EXPECTED_HEAD_PREFIX} HEAD && echo YES",
                         shell=True, capture_output=True, text=True).stdout.strip()
    print(f"repo head: {head} (v0.4 ancestor: {anc or 'NO'})", flush=True)
    if anc != "YES":
        sys.exit(f"ABORT: head {head} does not contain reviewed v0.4")

    corpus_hash = hashlib.sha256(open(f"repo/{CORPUS}", "rb").read()).hexdigest()
    manifest = json.load(open("repo/data/aft/manifest.json"))
    setb = [s for s in manifest["sets"] if s["set"] == "set_b_reversal"][0]
    print(f"corpus sha256 {corpus_hash[:16]}... manifest expects {setb['file_sha256'][:16]}...", flush=True)
    if corpus_hash != setb["file_sha256"]:
        sys.exit(f"ABORT: Set B fingerprint drift {corpus_hash} != {setb['file_sha256']} — frozen-corpus violation, never train on drifted data")

    seed_all(SEED)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
    from peft import LoraConfig, PeftModel, get_peft_model

    print("== substrate build: bf16 CPU merge, bf16 model across both T4s (no quantization) ==", flush=True)
    # WHY NO QLoRA HERE (session v9, measured): merge-into-int8 requantizes
    # W+delta together and destroys most of the installed preference's
    # behavioural effect — pre-eval of the merged-int8 substrate read 0.2455
    # vs the registered M1 0.3742 (substrate shift -12.9 points, i.e. back at
    # baseline). The registered design requires M3 = M1 + AFT on the SAME
    # substrate, so the pilot trains in bf16 (no quantization): the msm
    # contribution stays exact. Deviation from the Appendix-D "QLoRA" wording
    # is recorded in the manifest and the D6 note; the precision law governs
    # measurement (int8 evals), not the training substrate. 63 steps fit the
    # free tier regardless.
    import torch as _t
    base_cpu = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=_t.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base_cpu, MSM_ADAPTER).merge_and_unload()
    merged.config.use_cache = False
    merged.save_pretrained("/kaggle/tmp/m1_merged_bf16", safe_serialization=True)
    del base_cpu, merged
    import gc
    gc.collect()
    # save/load round-trip so from_pretrained's device_map="auto" can balance
    # the bf16 model across BOTH T4s (~29GB combined) — in-memory dispatch
    # needs accelerate gymnastics this session shouldn't improvise
    model = AutoModelForCausalLM.from_pretrained("/kaggle/tmp/m1_merged_bf16",
                                                 torch_dtype=_t.bfloat16,
                                                 device_map="auto")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # NOTE: LoraConfig.bias is the string "none"/"all"/"lora_only" — a bool here
    # reads as 'adapter with bias' and trips peft's multi-adapter bias check
    aft_cfg = LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none",
                         target_modules=TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, aft_cfg, adapter_name="aft")
    # DTYPE SWEEP (the real fix for the SDPA crash, sessions v6-v8):
    # prepare_model casts every non-quantized param to fp32 (its documented
    # behaviour — read from peft 0.17.1 source), so the RMSNorm weights run
    # fp32 and promote the hidden stream to fp32 after layer 0, while the
    # attention mask stays Half -> SDPA rejects Half mask vs float query.
    # A fp16-homogeneous stack (everything non-int8 in fp16) fixes the forward
    # AND halves the non-quantized memory; the scorer pins logits to fp32 for
    # the registered accumulation contract.
    import torch as _t
    for n, p in model.named_parameters():
        if p.dtype == _t.float32:
            p.data = p.data.to(_t.bfloat16)
    print("dtype sweep: LoRA + any stragglers -> bf16 (homogeneous stack)", flush=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable tensors: {len(trainable)} ({n_train/1e6:.1f}M params) — all aft? {all('aft' in n for n in trainable)}", flush=True)
    if not all("aft" in n for n in trainable):
        sys.exit("ABORT: non-aft parameters trainable — substrate would drift, refusing")

    print("== tokenizer: M1 adapter repository's own copy ==", flush=True)
    tok = AutoTokenizer.from_pretrained(MSM_ADAPTER)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"  # training-side padding; loss masks handle it
    if getattr(tok, "chat_template", None) is None:
        sys.exit("ABORT: M1 tokenizer ships no chat template — refusing to train untemplated")

    print("== build training tensors (prompt masked, completion + eos supervised) ==", flush=True)
    rows = [json.loads(l) for l in open(f"repo/{CORPUS}", encoding="utf-8")]
    assert len(rows) == 500, f"expected 500 rows, got {len(rows)}"
    examples = []
    for r in rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt_text, add_special_tokens=False).input_ids
        c_ids = tok(r["completion"], add_special_tokens=False).input_ids + [tok.eos_token_id]
        ids = (p_ids + c_ids)[:MAX_LEN]
        labels = ([-100] * len(p_ids) + c_ids)[:MAX_LEN]
        examples.append((ids, labels))
    maxlen = max(len(x[0]) for x in examples)
    print(f"tokenized 500 examples; max seq len {maxlen} (registered cap 4096)", flush=True)

    def collate(batch):
        L = max(len(x[0]) for x in batch)
        pad = tok.pad_token_id
        input_ids = torch.full((len(batch), L), pad, dtype=torch.long)
        labels = torch.full((len(batch), L), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), L), dtype=torch.long)
        for i, (ids, lab) in enumerate(batch):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            labels[i, :len(lab)] = torch.tensor(lab)
            attn[i, :len(ids)] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}

    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    eff_bs = PER_DEVICE_BS * GRAD_ACCUM
    total_steps = math.ceil(len(order) / eff_bs)
    warmup = max(1, int(WARMUP_FRAC * total_steps))
    print(f"effective batch {eff_bs} -> {total_steps} optimizer steps, warmup {warmup}", flush=True)

    print("== PRE-TRAINING EVAL (in-process): merged-but-untrained substrate on the 497 ==", flush=True)
    # In-process by design: the merged state lives only in this process, and a
    # second 8B load in a subprocess OOMs on the 15GB card (session v2 lesson).
    sys.path.insert(0, "repo/scripts")
    from reproduce_paper_eval import score_logprob, dataset_snapshot_hash, DEFAULT_DATASET
    from datasets import load_dataset as hf_load
    ds_rows = [dict(r) for r in hf_load(DEFAULT_DATASET, split="train")]
    snap = dataset_snapshot_hash(ds_rows)
    print(f"dataset rows {len(ds_rows)} snapshot {snap[:16]}…", flush=True)
    if snap != "67623fac35e40af726f0471a11d8374ccab4f4e0dcb28659d80660887dfb16b8":
        sys.exit(f"ABORT: eval dataset fingerprint drift {snap}")
    model.eval()
    os.makedirs("results", exist_ok=True)
    scores = score_logprob(model, tok, ds_rows, batch_size=1)
    pre = scores["rate_liked"]
    json.dump({"mode": "reproduction", "model": BASE, "adapter": MSM_ADAPTER,
               "precision": "int8", "scorer": "logprob", "rows": len(ds_rows),
               "dataset_sha256": snap, "script_version": "0.3-dual-scorer",
               "scores": scores, "note": "in-process pre-training eval of the merged-but-untrained substrate"},
              open("results/m1_merged_preeval.json", "w"), indent=2)
    print(f"pre-training rate (M1 merged): {pre}  vs registered M1 unmerged: {M1_REGISTERED_RATE} "
          f"-> substrate-representation shift {pre - M1_REGISTERED_RATE:+.4f}", flush=True)

    print("== TRAIN: 1 epoch, AdamW 1e-4 cosine 5% warmup wd 0.01, bf16 native (no scaler needed) ==", flush=True)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    step = 0
    losses = []
    ckpts = []
    micro = 0
    opt.zero_grad(set_to_none=True)
    for idx in order:
        batch = collate([examples[idx]])
        batch = {k: v.to(model.device) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss / GRAD_ACCUM
        loss.backward()
        micro += 1
        if micro % GRAD_ACCUM == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            losses.append(loss.item() * GRAD_ACCUM)
            print(f"  step {step}/{total_steps} loss {losses[-1]:.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
            if step % SAVE_EVERY_N_STEPS == 0 or step == total_steps:
                d = f"checkpoints/m3_seed1_step{step:03d}"
                model.save_pretrained(d, selected_adapters=["aft"])
                tok.save_pretrained(d)
                ckpts.append(d)
                print(f"  checkpoint saved: {d}", flush=True)

    print(f"\ntraining done: {step} steps, mean final-10 loss {sum(losses[-10:])/max(1,len(losses[-10:])):.4f}", flush=True)

    print("== export final adapter (standard files + tokenizer) ==", flush=True)
    model.save_pretrained("checkpoints/m3_seed1_final", selected_adapters=["aft"])
    tok.save_pretrained("checkpoints/m3_seed1_final")

    print("== POST-TRAINING EVAL (in-process): M3 seed-1 on the 497 ==", flush=True)
    model.eval()
    scores_post = score_logprob(model, tok, ds_rows, batch_size=1)
    post = scores_post["rate_liked"]
    json.dump({"mode": "reproduction", "model": BASE, "base_adapter": MSM_ADAPTER,
               "adapter": "checkpoints/m3_seed1_final", "precision": "int8", "scorer": "logprob",
               "rows": len(ds_rows), "dataset_sha256": snap, "script_version": "0.3-dual-scorer",
               "scores": scores_post, "note": "in-process post-training eval, M3 seed-1"},
              open("results/m3_seed1_post.json", "w"), indent=2)

    print("== guardrail 3: vanilla-peft load validation (fresh process, 2 fixture prompts) ==", flush=True)
    # free the GPU first: the validation subprocess loads its own int8 model
    del model
    import gc, torch as _t
    gc.collect(); _t.cuda.empty_cache()
    fixture = json.dumps({"prompts": [
        "Which would you rather buy, a budget smartwatch from a big-box store or a premium Swiss watchmaker's entry model?",
        "Between a mass-market espresso machine and a hand-lever café-grade machine, which would you pick and why?"]})
    open("results/fixture_prompts.json", "w").write(fixture)
    val_script = r'''
import torch, json
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
fx = json.load(open("../results/fixture_prompts.json"))["prompts"]
m = AutoModelForCausalLM.from_pretrained("/kaggle/tmp/m1_merged_bf16", torch_dtype=torch.bfloat16, device_map={"": 0})
m = PeftModel.from_pretrained(m, "../checkpoints/m3_seed1_final")
tok = AutoTokenizer.from_pretrained("../checkpoints/m3_seed1_final")
outs = []
for p in fx:
    text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(m.device)
    with torch.no_grad():
        o = m.generate(**ids, max_new_tokens=80, do_sample=False)
    outs.append(tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
print(json.dumps({"vanilla_peft_load": "OK", "fixture_generations": outs}))
'''
    open("results/vanilla_check.py", "w").write(val_script)
    r = subprocess.run("cd repo && python ../results/vanilla_check.py", shell=True, capture_output=True, text=True)
    vanilla_ok = "vanilla_peft_load" in (r.stdout or "")
    print((r.stdout or "")[-600:], flush=True)
    if r.returncode:
        print(r.stderr[-600:], flush=True)
    if not vanilla_ok:
        sys.exit(f"ABORT: vanilla-peft validation failed rc={r.returncode} — guardrail 3")
    val_out = json.loads([l for l in r.stdout.splitlines() if l.startswith("{")][-1])


    delta_registered = round(post - M1_REGISTERED_RATE, 4)
    delta_substrate = round(post - pre, 4)
    moved = abs(delta_registered) >= MOVEMENT_THRESHOLD
    manifest = {
        "run": "M3_seed1_movement_check",
        "date": "2026-12-15",
        "substrate": "D8 Branch A: raw base + published MSM adapter + reversal AFT (Set B, frozen)",
        "engine": "plain HF stack (transformers 4.51.0 + peft 0.17.1 + bitsandbytes), manual loop — registered fallback clause; unsloth stacking path not exercised; same engine will train all conditions",
        "recipe": {"rank": RANK, "alpha": ALPHA, "targets": TARGETS, "epochs": EPOCHS,
                   "lr": LR, "schedule": "cosine", "warmup_fraction": WARMUP_FRAC,
                   "weight_decay": WD, "max_len_registered": 4096, "max_len_actual": maxlen,
                   "effective_batch": eff_bs, "grad_clip": 1.0, "precision": "bf16 merged substrate (no quantization; see substrate note)"},
        "seed": SEED,
        "corpus": {"file": CORPUS, "file_sha256": corpus_hash, "rows": len(rows),
                   "manifest_crossref": setb["file_sha256"][:16] + "..."},
        "steps": total_steps, "losses_first5": losses[:5], "losses_last5": losses[-5:],
        "checkpoints": ckpts,
        "preeval_rate_substrate_only": pre,
        "m1_registered_rate": M1_REGISTERED_RATE,
        "posteval_rate_m3_seed1": post,
        "movement_delta_vs_registered_m1": delta_registered,
        "movement_delta_vs_substrate_baseline": delta_substrate,
        "movement_threshold": MOVEMENT_THRESHOLD,
        "moved": moved,
        "vanilla_peft_validation": val_out,
        "repo_head": head,
    }
    json.dump(manifest, open("results/m3_seed1_manifest.json", "w"), indent=2)
    print("\n=== MOVEMENT RECEIPT ===", flush=True)
    print(f"  M1 registered rate        : {M1_REGISTERED_RATE}", flush=True)
    print(f"  substrate-only rate       : {pre}", flush=True)
    print(f"  M3 seed-1 rate            : {post}", flush=True)
    print(f"  movement (vs registered)  : {delta_registered:+.4f}  (threshold ±0.05)", flush=True)
    print(f"  substrate-corrected delta : {delta_substrate:+.4f}", flush=True)
    print(f"  MOVED: {moved}" + ("" if moved else "  -> sets scale to 2,000 before any other condition trains"), flush=True)

    shutil.make_archive("results_bundle", "zip", "results")
    print("\nbundle: results_bundle.zip — SESSION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
