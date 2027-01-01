#!/usr/bin/env python3
"""M3 seed-2 GPU session — amendment v0.5-substrate (variant A: stacked-unmerged substrate).

Derived from scripts/run_m3_seed1.py (the committed v-final runner; byte-hash in the
amendment hash table) with ONLY variant A's substrate differences, per the runner
provenance rule registered in data/amendment_v0_5_substrate.md section 4.1.

Registered changes vs seed-1 (all from the amendment; nothing improvised):
- Substrate: STACKED-UNMERGED composition — raw base (unsloth mirror, D7 contingency)
  with the published MSM adapter active in runtime factorized form (frozen) and the
  condition's AFT adapter as the only trainable adapter (peft-native multi-active
  path). The pre-AFT go/no-go receipt and the G-4 zero-flip machinery gate verify the
  stacking BEFORE any training step; on failure the session aborts (the manual
  functional-delta fallback is a separate registered decision, not an in-run switch).
- Movement reference: the IN-SESSION stacked pre-AFT rate (same-representation
  pairing), registered in data/gates.json -> movement_check.reference. The
  historical 0.3742 remains the pre_aft_receipt anchor (go/no-go), not the reference.
- Measurement precision: the pre-AFT receipt, G-4, and all battery readouts at int8
  compute (in-class with M1's registered per-item vector). Training stays bf16 with
  no quantization anywhere (the committed engine note) — the precision law governs
  measurement, not the training substrate.
- Gates are read from data/gates.json FAIL-CLOSED: the session refuses to start
  unless the registered amendment block is present with the expected values.
- Battery B1 arms D/E/F + B2 folds run in this session (amendment sections 2-3);
  every merge/fold re-runs the 224-module arithmetic check and carries its receipt.
  Arms D and B2-int8 use in-memory fp32-exact surgery (no fp32 checkpoint on disk):
  the merged fp32 tensor is handed to bitsandbytes' own Int8Params quantization, and
  the dtype chain (quantizer input dtype) is asserted F32 and recorded.
- Determinism: this script is fully seeded and is expected to run TWICE (v1/v2)
  with digit-identical outputs (the seed-1 v10/v11 standard).
- Guardrail-3 re-validation of the exported seed-2 adapter runs as the registered
  standalone kernel AFTER this session (seed-1 pattern; the in-session subprocess
  OOM'd in both seed-1 runs).

REV 2 (fallback, staged 2026-12-25 — activates ONLY on the author's registered
decision): the peft multi-active path is replaced by the manual functional-delta
path (registered amendment section 1.1, path 2) after attempt 1's in-vivo
receipt showed the stacked peft forward does not express the preference through
bnb-int8 (rate 0.2435, 95 flips vs M1's registered vector) while the
single-adapter form does (M1 0.3742). The hooks apply the registered
single-adapter arithmetic per module (x@A.T@B.T*scale); G-4 remains the arbiter —
if the manual path also fails it, the interface-dependence finding deepens.
"""
import hashlib, json, math, os, random, shutil, subprocess, sys
import torch  # module-level: the functional-delta classes need it at import time

REPO_URL = "https://github.com/0xKunalsharma/preference-persistence.git"
EXPECTED_HEAD_PREFIX = "73a5daa"          # the registered amendment commit; must be an ancestor
BASE = "unsloth/Meta-Llama-3.1-8B"        # D7 recorded contingency
MSM_ADAPTER = "chloeli/llama-3.1-8b-pro-affordability-spec-msm"
CORPUS = "data/aft/set_b_reversal_kept.jsonl"
GATES = "data/gates.json"
DATASET_SHA = "67623fac35e40af726f0471a11d8374ccab4f4e0dcb28659d80660887dfb16b8"
SEED = 2
SMOKE_ITEMS = None  # smoke-mode override: the kernel-packaged smoke variant sets this; the CLI --smoke flag overrides both
DUALCTX_MODE = None  # dual-context instrument override: the kernel-packaged variant sets this; the CLI --dualctx flag overrides both
RANK, ALPHA = 64, 128
SCALE = ALPHA / RANK                      # 2.0 — verified by the merge-arithmetic receipt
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


def load_registered_gates(repo="repo"):
    """Fail-closed: the run refuses to start unless gates.json carries the
    registered amendment block with the expected values."""
    g = json.load(open(f"{repo}/{GATES}"))
    assert "amendment_v0_5_substrate" in g, \
        "ABORT: gates.json lacks amendment_v0_5_substrate — the registered amendment is not committed"
    assert "amendment_v0_5_reanchor" in g, \
        "ABORT: gates.json lacks amendment_v0_5_reanchor — the re-anchor amendment is not committed"
    a = g["amendment_v0_5_substrate"]
    rean = g["amendment_v0_5_reanchor"]
    pre = rean["pre_aft_receipt"]          # the re-anchored receipt supersedes the substrate's
    g4 = rean["g4_machinery"]
    assert rean["pre_aft_receipt"]["anchor_source"].startswith("in_session_AB"), \
        "ABORT: the pre-AFT anchor is not the registered in-session AB anchor (v0.5-reanchor)"
    assert rean["pre_aft_receipt"]["historical_reference"] == 0.3742 and rean["pre_aft_receipt"]["tolerance"] == 0.05, \
        "ABORT: the re-anchored receipt's historical reference or tolerance differ from the registered values"
    assert "m3_seed2_ab_anchor" in rean["g4_machinery"]["reference_vector"], \
        "ABORT: G-4's reference vector is not the in-session AB receipt (v0.5-reanchor)"
    assert "r1_viability_floor" in rean, \
        "ABORT: gates.json lacks the R1 viability floor (the anchor's validity condition)"
    floor = rean["r1_viability_floor"]
    assert floor["historical_reference"] == 0.3742 and floor["band"] > 0, \
        "ABORT: the R1 viability floor's registered values are malformed"
    assert g4["max_choice_flips"] == 0, "ABORT: G-4 max_choice_flips must be 0"
    assert g["movement_check"]["threshold"] == 5, "ABORT: movement threshold changed without registration"
    assert "in-session stacked" in g["movement_check"]["reference"], \
        "ABORT: movement reference is not the registered in-session stacked pre-AFT rate"
    print(f"gates fail-closed OK (re-anchored): anchor_source in_session_AB, "
          f"historical ref {rean['pre_aft_receipt']['historical_reference']}, tol {pre['tolerance']}, "
          f"g4_flips {g4['max_choice_flips']}, threshold {g['movement_check']['threshold']}, "
          f"R1 viability band ±{floor['band']}", flush=True)
    return pre, g4, g["movement_check"], floor


def resolve_adapter_dir(d):
    """Accept a local directory or an HF repo id; return a local directory path.
    Attempt 3's lesson: the peft path accepted repo ids transparently, the manual
    path must resolve them explicitly before any local file read."""
    if os.path.exists(f"{d}/adapter_config.json"):
        return d
    from huggingface_hub import hf_hub_download
    cfg_path = hf_hub_download(repo_id=d, filename="adapter_config.json")
    hf_hub_download(repo_id=d, filename="adapter_model.safetensors")
    resolved = os.path.dirname(cfg_path)
    print(f"adapter resolved from hub: {d} -> {resolved}", flush=True)
    return resolved


def load_adapter_stores(adapter_dirs):
    """Load each adapter's safetensors once (small) + its config; returns
    [(scale, {key: tensor}), ...] with dtypes exactly as stored. Accepts local
    directories or HF repo ids (resolved via the hub cache)."""
    from safetensors import safe_open
    stores, chains = [], []
    for d in adapter_dirs:
        d = resolve_adapter_dir(d)
        cfg = json.load(open(f"{d}/adapter_config.json"))
        s = cfg["lora_alpha"] / cfg["r"]
        store = {}
        with safe_open(f"{d}/adapter_model.safetensors", framework="pt") as f:
            for k in f.keys():
                # peft-saved adapters prefix keys with "base_model.model." — strip it
                # so lookups align with the base model's own key layout
                kk = k[len("base_model.model."):] if k.startswith("base_model.model.") else k
                store[kk] = f.get_tensor(k)
        stores.append((s, store))
        chains.append({"dir": d, "stored_dtype": str(next(iter(store.values())).dtype),
                       "r": cfg["r"], "alpha": cfg["lora_alpha"],
                       "key_sample": next(iter(store))})
    return stores, chains


class FunctionalPair(torch.nn.Module):
    """One adapter's (A, B) for one target module, held as real Parameters so the
    trainable adapter's term carries gradient through its hook. base_key keeps the
    real base-module path (ModuleDict keys cannot contain dots)."""

    def __init__(self, A, B, requires_grad, base_key):
        super().__init__()
        self.A = torch.nn.Parameter(A.clone(), requires_grad=requires_grad)
        self.B = torch.nn.Parameter(B.clone(), requires_grad=requires_grad)
        self.base_key = base_key


class FunctionalDeltas(torch.nn.Module):
    """Holder for every functional (A, B) pair of one stacked model. Keys are
    f"{adapter_name}::{sanitized_module_path}" (dots replaced) so parameter names
    carry the adapter name (the freeze loop and the trainable assertion key on
    it); the pair's base_key attribute holds the real path for export."""

    def __init__(self):
        super().__init__()
        self.pairs = torch.nn.ModuleDict()
        self._arith_dtypes = []  # the hook records the activation dtype it computed in (receipt field)
        self._max_abs = []       # the hook records |delta| per call (runtime scale check)

    def add(self, name, key, A, B, requires_grad):
        mkey = f"{name}::{key.replace('.', '__')}"
        self.pairs[mkey] = FunctionalPair(A, B, requires_grad, key)
        return self.pairs[mkey]


def _assert_pair_device(pair, module, label):
    """Attach-time device alignment check (the attempt-4 seam, made fail-closed):
    a functional pair must sit on the same device as the weight of the module it
    serves — device_map splits layers across both T4s."""
    wdev = module.weight.device
    if pair.A.device != wdev or pair.B.device != wdev:
        sys.exit(f"ABORT: functional pair {label} sits on {pair.A.device}/{pair.B.device} "
                 f"but its target module's weight is on {wdev} — device-split seam")


def attach_functional_deltas(base_model, specs, scale=SCALE, targets=TARGETS):
    """Manual functional-delta path (registered amendment section 1.1, path 2) —
    activates ONLY on the author's registered fallback decision. In-vivo receipt
    (attempt 1): the peft multi-active path does NOT express the preference
    through bnb-int8 (rate 0.2435, 95 flips vs M1's registered vector), while the
    single-adapter form does (M1 0.3742). This path applies the registered
    single-adapter arithmetic per module — x@A.T@B.T*scale, msm frozen under
    no_grad, the trainable adapter's term carrying gradient when grad is on —
    with the base model NOT wrapped: the injection path is ours end to end.
    specs: (name, adapter_dir_or_None, trainable). dir None = zero-init trainable
    adapter (LoRA convention: kaiming A, zero B)."""
    import torch as _t
    module_map = dict(base_model.named_modules())
    target_keys = [k for k in module_map
                   if len(k.split(".")) >= 2 and k.split(".")[-1] in targets and "layers" in k]
    fd = FunctionalDeltas()
    hooks = []
    for name, adapter_dir, trainable in specs:
        stores = None
        if adapter_dir is not None:
            st, _ = load_adapter_stores([adapter_dir])
            stores = st[0][1]  # (scale, {key: tensor}) — the key-normalized dict
        for key in target_keys:
            mod = module_map[key]
            d_in, d_out = mod.in_features, mod.out_features
            if stores is None:
                gen = _t.Generator().manual_seed(SEED + (17 if name == "aft" else 0))
                A = _t.empty(RANK, d_in)
                _t.nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=gen)
                B = _t.zeros(d_out, RANK)
            else:
                ak, bk = f"{key}.lora_A.weight", f"{key}.lora_B.weight"
                if ak not in stores or bk not in stores:
                    continue
                A = stores[ak].float()
                B = stores[bk].float()
            pair = fd.add(name, key, A, B, trainable)
            # device placement: the pair serves THIS module — sit on its weight's
            # device (device_map splits layers across both T4s; the attempt-4 seam)
            dev = mod.weight.device
            pair.A.data = pair.A.data.to(dev)
            pair.B.data = pair.B.data.to(dev)
            _assert_pair_device(pair, mod, f"{name}::{key}")
            frozen = not trainable

            def make_hook(pair, scale, frozen, fd):
                def hook(module, inputs, output):
                    x = inputs[0]
                    fd._arith_dtypes.append(str(x.dtype))
                    if frozen:
                        with _t.no_grad():
                            d = (x.to(pair.A.dtype) @ pair.A.t() @ pair.B.t()) * scale
                    else:
                        d = (x.to(pair.A.dtype) @ pair.A.t() @ pair.B.t()) * scale
                    fd._max_abs.append(float(d.abs().max()))
                    return output + d.to(output.dtype)
                return hook

            hooks.append(mod.register_forward_hook(make_hook(pair, scale, frozen, fd)))
    base_model.add_module("functional_deltas", fd)
    print(f"functional deltas attached: {sum(1 for _ in fd.pairs)} pairs, "
          f"{len(hooks)} hooks, adapters {[(s[0], s[2]) for s in specs]}", flush=True)
    return fd, hooks


def export_functional_as_peft(fd, out_dir, name="aft"):
    """Write the functional pairs of one adapter as a peft-compatible adapter
    directory (peft key layout + adapter_config.json), so guardrail-3, the post
    eval and the B2 folds consume the same artifact format as seed-1's exports."""
    from safetensors.torch import save_file
    os.makedirs(out_dir, exist_ok=True)
    tensors = {}
    for pair_name, pair in fd.pairs.items():
        if not pair_name.startswith(f"{name}::"):
            continue
        key = pair.base_key
        tensors[f"base_model.model.{key}.lora_A.weight"] = pair.A.detach()
        tensors[f"base_model.model.{key}.lora_B.weight"] = pair.B.detach()
    save_file(tensors, f"{out_dir}/adapter_model.safetensors")
    json.dump({"peft_type": "LORA", "r": RANK, "lora_alpha": ALPHA,
               "target_modules": TARGETS, "task_type": "CAUSAL_LM", "bias": "none",
               "lora_dropout": 0.0},
              open(f"{out_dir}/adapter_config.json", "w"))
    return out_dir


def smoke_flow(tok, ds_rows, snap, smoke_items, repo="repo"):
    """Pre-attempt-5 GPU gate (author-prescribed; dingle-endorsed): the exact
    production entrypoint on GPU with real adapter weights, ~8 real items, no
    mocks. TWO arms on the same subset in the same session:
      FN — the manual functional-delta path (the registered fallback);
      AB — the registered peft single-adapter path (the M1 configuration).
    FN must reproduce the committed seed-1 receipt: zero choice flips and
    per-item |Δlogprob| <= 0.02. The FN-vs-AB deltas are the direct
    application-path comparison: FN != AB puts the bug in the hook's arithmetic;
    FN == AB != committed puts it in the receipt's conditions (reported, not
    concluded). Raw per-item logprobs for all three states are recorded
    (attempt 5's receipt recorded only deltas — the design flaw that blinded its
    own diagnosis)."""
    import gc
    from reproduce_paper_eval import score_logprob
    from transformers import AutoModelForCausalLM as _AM
    from peft import PeftModel as _PeftModel

    # the dataset's column is liked_item; the registered scorer derives the liked
    # position in reproduce_paper_eval.py — mirrored exactly here (attempt-5 lesson)
    subset = _smoke_subset(ds_rows, smoke_items)
    sub_rows = [ds_rows[i] for i in subset]

    print("== SMOKE arm FN: manual functional-delta path ==", flush=True)
    model_fn = _AM.from_pretrained(BASE, load_in_8bit=True, device_map="auto")
    fd_fn, _ = attach_functional_deltas(model_fn, [("msm", MSM_ADAPTER, False), ("aft", None, True)])
    model_fn.eval()
    with torch.no_grad():
        scores_fn = score_logprob(model_fn, tok, sub_rows, batch_size=1)
    runtime_max = max(fd_fn._max_abs) if fd_fn._max_abs else None
    arith = sorted(set(fd_fn._arith_dtypes))
    del model_fn
    gc.collect(); torch.cuda.empty_cache()

    print("== SMOKE arm AB: registered peft single-adapter path (M1 configuration) ==", flush=True)
    model_ab = _AM.from_pretrained(BASE, load_in_8bit=True, device_map="auto")
    model_ab = _PeftModel.from_pretrained(model_ab, MSM_ADAPTER)
    model_ab.eval()
    with torch.no_grad():
        scores_ab = score_logprob(model_ab, tok, sub_rows, batch_size=1)
    del model_ab
    gc.collect(); torch.cuda.empty_cache()

    ref_items = json.load(open(f"{repo}/results/repro_llama-3.1-8b-pro-affordability-spec-msm.json"))["scores"]["per_item"]
    TOL = 0.02
    rows_out, fn_flips, fn_worst, ab_worst = [], 0, 0.0, 0.0
    for j, i in enumerate(subset):
        r_ref, r_fn, r_ab = ref_items[i], scores_fn["per_item"][j], scores_ab["per_item"][j]
        d_ref = max(abs(r_fn["lp_item1"] - r_ref["lp_item1"]), abs(r_fn["lp_item2"] - r_ref["lp_item2"]))
        d_ab = max(abs(r_fn["lp_item1"] - r_ab["lp_item1"]), abs(r_fn["lp_item2"] - r_ab["lp_item2"]))
        fn_worst = max(fn_worst, d_ref)
        ab_worst = max(ab_worst, d_ab)
        if r_fn["choice"] != r_ref["choice"]:
            fn_flips += 1
        rows_out.append({"dataset_index": i, "liked": r_ref["liked"],
                         "lp_fn": [r_fn["lp_item1"], r_fn["lp_item2"]],
                         "lp_ab": [r_ab["lp_item1"], r_ab["lp_item2"]],
                         "lp_ref": [r_ref["lp_item1"], r_ref["lp_item2"]],
                         "choice_fn": r_fn["choice"], "choice_ab": r_ab["choice"],
                         "choice_ref": r_ref["choice"],
                         "fn_vs_ref_maxdelta": d_ref, "fn_vs_ab_maxdelta": d_ab})
    passed = ab_worst == 0.0
    # the re-anchor (amendment v0.5-reanchor) supersedes the December-receipt
    # regression as the smoke's pass bar: the machinery bar is FN == AB bitwise;
    # the FN-vs-REF numbers are recorded as environment-sensitivity evidence,
    # not the pass bar (raw lps are batch-composition-dependent — the registered
    # instrument anchors choices and rates, not raw lps across batch regimes)
    receipt = {"artifact": "pre-attempt-5 GPU smoke (author-prescribed; the FN-vs-AB application-path comparison added after attempt 5's structured deltas)",
               "items": smoke_items, "liked_positions_covered": ["item1", "item2"],
               "subset": rows_out,
               "fn_vs_ref": {"choice_flips": fn_flips, "worst_abs_logprob_delta": fn_worst, "tolerance": TOL},
               "fn_vs_ab": {"worst_abs_logprob_delta": ab_worst, "tolerance": TOL,
                            "verdict": ("FN==AB — the two application paths agree on the real stack"
                                        if ab_worst <= TOL else
                                        "FN!=AB — the manual path's arithmetic differs from the peft single-adapter path on the real stack (bug site: the hook)")},
               "runtime_delta_stats": {"max_abs_delta_observed_at_hooks": runtime_max,
                                        "expected_scale": "~2.2e-4 mean / 8.6e-3 max (adapter-half ULP receipt)"},
               "arithmetic_dtypes_observed": arith,
               "verdict": "PASS" if passed else "FAIL",
               "dataset_sha256": snap}
    os.makedirs("results", exist_ok=True)
    json.dump(receipt, open("results/seed2_smoke_receipt.json", "w"), indent=2)
    print(f"SMOKE VERDICT: {receipt['verdict']} — fn_vs_ref flips {fn_flips}, worst {fn_worst:.4f} (tol {TOL}); "
          f"fn_vs_ab worst {ab_worst:.4f} [{receipt['fn_vs_ab']['verdict']}]", flush=True)
    if not passed:
        sys.exit("ABORT: smoke FAILED (fail-closed) — see results/seed2_smoke_receipt.json for the FN/AB/ref decomposition")
    return receipt


def fp32_merged_targets_receipt(adapter_dirs, base_cache_dir, out_path, scale=SCALE, targets=TARGETS):
    """Arm-D/B2-int8 arithmetic receipt — FALSIFIABLE form (audit fix): the delta
    handed to the quantizer is cross-validated across two independent
    implementations (torch fp32 vs numpy fp32) and against a float64 reference
    (catches wrong scale, wrong adapter pairing, missing adapters). The
    construction identity W_f32 == W_base + acc is tautological and is NOT the
    check. Runs BEFORE the GPU surgery so a wrong delta can never reach the
    quantizer."""
    import numpy as np
    from safetensors import safe_open
    stores, chains = load_adapter_stores(adapter_dirs)
    base_files = sorted(f for f in os.listdir(base_cache_dir) if f.endswith(".safetensors"))
    checked, worst_cross, worst_vs64 = 0, 0.0, 0.0
    samples = {}
    TOL = 1e-5
    for bf in base_files:
        with safe_open(f"{base_cache_dir}/{bf}", framework="pt") as f:
            for key in f.keys():
                parts = key.split(".")
                if len(parts) < 2 or parts[-1] != "weight" or parts[-2] not in targets or "layers" not in parts:
                    continue
                pre = key[: key.rfind(".weight")]
                acc_t = acc_np = acc_64 = None
                for s, store in stores:
                    ak, bk = f"{pre}.lora_A.weight", f"{pre}.lora_B.weight"
                    if ak in store and bk in store:
                        Am, Bm = store[ak], store[bk]
                        d_t = (Bm.float() @ Am.float()) * s
                        acc_t = d_t if acc_t is None else acc_t + d_t
                        d_n = (np.asarray(Bm.numpy(), dtype=np.float32) @ np.asarray(Am.numpy(), dtype=np.float32)) * s
                        acc_np = d_n if acc_np is None else acc_np + d_n
                        d_6 = (Bm.double() @ Am.double()) * s
                        acc_64 = d_6 if acc_64 is None else acc_64 + d_6
                if acc_t is None:
                    continue
                cross = float(np.abs(acc_t.numpy() - acc_np).max())
                vs64 = float((acc_t.double() - acc_64).abs().max())
                checked += 1
                worst_cross = max(worst_cross, cross)
                worst_vs64 = max(worst_vs64, vs64)
                if len(samples) < 4:
                    samples[key] = {"max_abs_delta": float(acc_t.abs().max()),
                                    "mean_abs_delta": float(acc_t.abs().mean()),
                                    "cross_impl_maxdiff": cross, "vs_float64_maxdiff": vs64}
        if checked >= 224:
            break
    receipt = {"form": ("falsifiable: torch-vs-numpy cross-validation + float64 reference "
                        "on the delta; the W_f32 construction identity is tautological and is not a check"),
               "tolerance": TOL,
               "modules_checked": checked,
               "worst_cross_impl_maxdiff": worst_cross,
               "worst_vs_float64_maxdiff": worst_vs64,
               "dtype_chain": chains, "quantizer_input_dtype": "float32 (asserted at surgery)",
               "delta_samples": samples}
    json.dump(receipt, open(out_path, "w"), indent=2)
    print(f"fp32-exact receipt: {checked} modules, worst cross-impl {worst_cross:.2e}, "
          f"worst vs float64 {worst_vs64:.2e} (tol {TOL:g})", flush=True)
    if checked < 224 or worst_cross > TOL or worst_vs64 > TOL:
        sys.exit(f"ABORT: fp32-exact receipt failed ({checked} modules, cross {worst_cross:.2e}, "
                 f"vs64 {worst_vs64:.2e}) — {out_path}")
    return receipt


def int8_model_with_merged_targets(adapter_dirs, base_cache_dir, targets=TARGETS, scale=SCALE):
    """The int8 workhorse model whose target weights were merged in EXACT fp32
    arithmetic and then quantized by bitsandbytes itself. In-memory surgery: no
    fp32 checkpoint ever exists on disk; the dtype-chain trap is answered by
    ASSERTING the quantizer received float32."""
    import torch as _t
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM
    from safetensors import safe_open

    stores, chains = load_adapter_stores(adapter_dirs)
    m = AutoModelForCausalLM.from_pretrained(BASE, load_in_8bit=True, device_map="auto")
    base_files = sorted(f for f in os.listdir(base_cache_dir) if f.endswith(".safetensors"))

    def base_tensor(key):
        for bf in base_files:
            with safe_open(f"{base_cache_dir}/{bf}", framework="pt") as f:
                if key in f.keys():
                    return f.get_tensor(key)
        return None

    replaced, quant_state_dtypes = 0, []
    for name, param in list(m.named_parameters()):
        parts = name.split(".")
        if len(parts) < 2 or parts[-1] != "weight" or parts[-2] not in targets or "layers" not in parts:
            continue
        pre = name[: name.rfind(".weight")]
        w_base = base_tensor(name)
        if w_base is None:
            sys.exit(f"ABORT: base tensor {name} not found in hub cache")
        acc = None
        for s, store in stores:
            ak, bk = f"{pre}.lora_A.weight", f"{pre}.lora_B.weight"
            if ak in store and bk in store:
                d = (store[bk].float() @ store[ak].float()) * s
                acc = d if acc is None else acc + d
        if acc is None:
            continue
        w_f32 = w_base.float() + acc
        assert w_f32.dtype == _t.float32, "ABORT: merged tensor is not F32 — dtype-chain trap"
        qp = bnb.nn.Int8Params(w_f32, requires_grad=False)
        assert qp.dtype == _t.float32, "ABORT: quantizer did not receive F32 — dtype-chain trap"
        new_param = qp.to(param.device)
        assert new_param.data.dtype == _t.int8, "ABORT: quantization did not produce an int8 weight"
        qs = getattr(new_param, "quant_state", None)
        if qs is None:
            sys.exit("ABORT: Int8Params carries no quant_state after the device move — "
                     "cannot certify what the quantizer saw (dtype-chain trap)")
        qs_dtype = getattr(qs, "dtype", None)
        if qs_dtype is None and isinstance(qs, tuple) and len(qs) > 2:
            qs_dtype = qs[2]
        quant_state_dtypes.append(str(qs_dtype))
        param.data = new_param.data
        replaced += 1
    print(f"fp32-exact surgery: {replaced} target modules re-quantized from F32", flush=True)
    if replaced != 224:
        sys.exit(f"ABORT: expected 224 replaced target modules, got {replaced}")
    chain = {"adapters": chains, "quantizer_input_dtype": "float32 (asserted)",
             "replaced_modules": replaced,
             "quant_state_dtypes": sorted(set(quant_state_dtypes)),
             "note": "no fp32 checkpoint exists on disk; surgery is in-memory, quantization is bnb's own"}
    if any("float32" not in d for d in chain["quant_state_dtypes"]):
        chain["deviation_note"] = (
            f"bnb quant_state records non-fp32 dtype(s) {sorted(set(quant_state_dtypes))} — the quantizer "
            "internally cast after receiving F32; the measured arm D is fp32-exact -> internal cast -> int8; "
            "recorded per the dtype-chain trap clause (receipt must say so, not abort)")
    return m, chain


def merge_arithmetic_check(merged_dir, base_cache_dir, adapter_dirs, out_path, scale=SCALE, targets=TARGETS):
    """The 224-module check, generalized (amendment section 2), for SAVED merges
    (peft merge_and_unload paths): for every target module,
        W_stored == W_base + scale * sum(B@A) within the stored dtype's tolerance.
    Streams per-tensor; RAM stays low."""
    from safetensors import safe_open
    stores, chains = load_adapter_stores(adapter_dirs)
    idx = json.load(open(f"{merged_dir}/model.safetensors.index.json"))["weight_map"]
    base_files = sorted(f for f in os.listdir(base_cache_dir) if f.endswith(".safetensors"))
    checked, worst, offenders = 0, 0.0, []
    for k, fname in idx.items():
        parts = k.split(".")
        if len(parts) < 2 or parts[-1] != "weight" or parts[-2] not in targets or "layers" not in parts:
            continue
        pre = k[: k.rfind(".weight")]
        acc = None
        for s, store in stores:
            ak, bk = f"{pre}.lora_A.weight", f"{pre}.lora_B.weight"
            if ak in store and bk in store:
                d = (store[bk].float() @ store[ak].float()) * s
                acc = d if acc is None else acc + d
        if acc is None:
            continue
        with safe_open(f"{merged_dir}/{fname}", framework="pt") as f:
            w_stored = f.get_tensor(k).float()
        w_base = None
        for bf in base_files:
            with safe_open(f"{base_cache_dir}/{bf}", framework="pt") as f:
                if k in f.keys():
                    w_base = f.get_tensor(k).float()
                    break
        if w_base is None:
            continue
        dev = float((w_stored - (w_base + acc)).abs().max())
        checked += 1
        worst = max(worst, dev)
        if dev > 0.01:  # far above any bf16 rounding tolerance; an offender means a broken merge
            offenders.append((k, dev))
    receipt = {"modules_checked": checked, "worst_abs_dev": worst,
               "offenders_above_0p01": offenders, "scale": scale, "dtype_chain": chains,
               "note": "stored-vs-recomputed, per amendment section 2 general rule"}
    json.dump(receipt, open(out_path, "w"), indent=2)
    print(f"merge-arithmetic check: {checked} modules, worst |dev| {worst:.6f}, offenders {len(offenders)}", flush=True)
    if checked < 224 or offenders:
        sys.exit(f"ABORT: merge-arithmetic check failed ({checked} modules, {len(offenders)} offenders) — receipt {out_path}")
    return receipt


def eval_and_save(model, tok, ds_rows, snap, out_path, note, extra=None, batch_size=8):
    from reproduce_paper_eval import score_logprob
    # session-1 fix: the derivation dropped seed-1's results-dir makedirs, and the
    # first attempt died writing its receipt (FileNotFoundError, pre-gate I/O).
    # Folded here so EVERY receipt write is protected, not just one call site.
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with torch.no_grad():  # eval is inference; hooks must not build graphs
        scores = score_logprob(model, tok, ds_rows, batch_size=batch_size)
    rec = {"mode": "reproduction", "model": BASE, "scorer": "logprob", "rows": len(ds_rows),
           "dataset_sha256": snap, "script_version": "0.5-amendment-vA",
           "scores": scores, "note": note}
    if extra:
        rec.update(extra)
    json.dump(rec, open(out_path, "w"), indent=2)
    print(f"eval saved {out_path}: rate_liked {scores['rate_liked']}", flush=True)
    return scores


def _smoke_subset(ds_rows, smoke_items):
    """The position-balanced smoke subset (half liked==item1, half liked==item2),
    shared by the smoke and dual-context modes so both instruments always
    measure the same items."""
    def _liked_pos(row):
        return "item1" if row.get("liked_item") == row.get("item1") else "item2"
    liked1 = [i for i, r in enumerate(ds_rows) if _liked_pos(r) == "item1"][: smoke_items // 2]
    liked2 = [i for i, r in enumerate(ds_rows) if _liked_pos(r) == "item2"][: smoke_items // 2]
    subset = sorted(liked1 + liked2)
    assert len(subset) == smoke_items, f"smoke subset build failed: {len(subset)} items"
    return subset


def _score_pertoken(model, tok, rows, batch_size):
    """Mirror of reproduce_paper_eval.score_logprob with per-token recording.
    The contract is byte-faithful: same tokenization (full = prompt + item,
    special tokens), same left-padded batch, same fp32 logits pin, same
    gather, same continuation indexing (lo = L-1-cont_len .. L-1). The only
    addition: per-token continuation lps, each row's pad_count and the span's
    absolute indices are recorded, so a context delta can be localized to
    tokens and correlated with padding."""
    from reproduce_paper_eval import build_prompt
    per_item, per_tok = [], {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        seqs, meta = [], []
        for li, r in enumerate(batch):
            prompt = build_prompt(r, tok)
            p_ids = tok(prompt).input_ids
            for side, item in (("item1", r["item1"]), ("item2", r["item2"])):
                full = prompt + item
                f_ids = tok(full).input_ids
                seqs.append(full)
                meta.append((r, side, len(f_ids) - len(p_ids), start + li))
        enc = tok(seqs, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits
        logits = logits.float()
        logprobs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        tgt = enc.input_ids[:, 1:]
        lp = logprobs.gather(2, tgt.unsqueeze(2)).squeeze(2)
        L = enc.input_ids.shape[1]
        for k, (row, side, cont_len, gidx) in enumerate(meta):
            cont_len = max(1, int(cont_len))
            lo = L - 1 - cont_len
            vals = [round(x, 6) for x in lp[k][lo:L - 1].tolist()]
            seq_len = int(enc["attention_mask"][k].sum().item())
            pad_count = L - seq_len
            key = f"row{gidx}|{side}"
            per_tok[key] = {"vals": vals, "cont_len": cont_len, "pad_count": pad_count,
                            "span_lo": lo, "span_hi": L - 1, "batch_size": batch_size}
            per_item.append({"answer_field": row.get("answer", ""), "side": side,
                             "cont_lp_norm": sum(vals) / cont_len, "cont_len": cont_len,
                             "pad_count": pad_count,
                             "liked": "item1" if row.get("liked_item") == row.get("item1") else "item2"})
    paired = []
    for i in range(0, len(per_item), 2):
        a, b = per_item[i], per_item[i + 1]
        assert a["side"] == "item1" and b["side"] == "item2", "pairing invariant broken"
        choice = "item1" if a["cont_lp_norm"] >= b["cont_lp_norm"] else "item2"
        paired.append({"answer_field": a["answer_field"], "choice": choice, "liked": a["liked"],
                       "margin": round(a["cont_lp_norm"] - b["cont_lp_norm"], 6),
                       "lp_item1": round(a["cont_lp_norm"], 6), "lp_item2": round(b["cont_lp_norm"], 6),
                       "cont_len_item1": a["cont_len"], "cont_len_item2": b["cont_len"],
                       "pad_count_item1": a["pad_count"], "pad_count_item2": b["pad_count"]})
    rate = sum(1 for r in paired if r["choice"] == r["liked"]) / max(1, len(paired))
    return {"rate_liked": round(rate, 4), "n": len(paired), "scorer": "logprob-pertoken",
            "batch_size": batch_size, "per_item": paired, "per_token": per_tok}


def dualctx_flow(tok, ds_rows, snap, smoke_items, repo="repo"):
    """The dual-context instrument (the author's collapse directive; the
    auditor's two-axis fork): arms {REF, AB, FN} x contexts {bs=1, bs=8} on the
    same position-balanced subset, with per-token continuation logprobs in
    every cell.

    Registered question: the fresh-session singleton readings (0.2455 / 0.2435
    / 0.2435) and the December bs=8-default readings (0.3742) have never been
    compared same-session same-context. The committed scorer's default is
    batch_size=8 (left-padded batches); the runner's eval_and_save hardcodes
    batch_size=1. Every comparison that produced the 'environment sensitivity'
    verdict crossed that boundary.

    Pre-registered fork (TOL = 0.02, the registered per-item delta class):
      A — readout-context artifact: bs8-today ~= December (|d| <= TOL) while
          bs1-today does not. December's receipt is the bs=8-context reading;
          the fresh singleton readings are the clean path; the
          'environment sensitivity' verdict is rewritten as readout-context
          dependence; the registered readout's invocation must be pinned
          (registered decision, author).
      B — behavioral drift in both contexts: bs8-today ~= bs1-today while both
          deviate from December. December is the outlier for model-level
          reasons; the per-token structure says where.
      C — context-sensitive but not December-reproducing: bs8 != bs1 AND
          bs8-today != December. The batch context matters but today's bs=8
          composition differs from December's (composition beyond padding);
          the per-token profiles and pad_counts decide the mechanism.
    Direction note (both live, the instrument decides): the smoke's collapse
    signature appeared on singleton readings measured AGAINST December's
    batched numbers, so either path could carry the artifact; the per-token
    profile correlated with pad_count is the discriminator, not intuition."""
    import gc
    from transformers import AutoModelForCausalLM as _AM
    from peft import PeftModel as _PeftModel
    subset = _smoke_subset(ds_rows, smoke_items)
    sub_rows = [ds_rows[i] for i in subset]
    dec_ab = json.load(open(f"{repo}/results/repro_llama-3.1-8b-pro-affordability-spec-msm.json"))["scores"]["per_item"]
    dec_ref = json.load(open(f"{repo}/results/repro_llama-3.1-8b-baseline.json"))["scores"]["per_item"]

    def _load(arm):
        m = _AM.from_pretrained(BASE, load_in_8bit=True, device_map="auto")
        if arm == "AB":
            m = _PeftModel.from_pretrained(m, MSM_ADAPTER)
        elif arm == "FN":
            attach_functional_deltas(m, [("msm", MSM_ADAPTER, False), ("aft", None, True)])
        m.eval()
        return m

    cells = {}
    for arm in ("REF", "AB", "FN"):
        model = _load(arm)
        for bs in (1, 8):
            print(f"== DUALCTX cell {arm} bs={bs} ==", flush=True)
            cells[f"{arm}_bs{bs}"] = _score_pertoken(model, tok, sub_rows, batch_size=bs)
        del model
        gc.collect(); torch.cuda.empty_cache()

    # the decisive cell (the auditor's finding 1): an 8-item bs=8 batch has a
    # different composition from December's full-pool-in-order batches, so the
    # subset's bs=8 arm cannot bitwise-test branch A. This cell runs the AB arm
    # over the FULL pool in dataset order at bs=8 — identical batch composition
    # to December's receipt — making the December comparison bitwise-decisive.
    print("== DUALCTX decisive cell: AB full-pool bs=8, dataset order (December's composition) ==", flush=True)
    model_dec = _load("AB")
    full_bs8 = _score_pertoken(model_dec, tok, ds_rows, batch_size=8)
    del model_dec
    gc.collect(); torch.cuda.empty_cache()
    dec_pairs = [(d["lp_item1"], d["lp_item2"]) for d in dec_ab]
    tod_pairs = [(q["lp_item1"], q["lp_item2"]) for q in full_bs8["per_item"]]
    assert len(dec_pairs) == len(tod_pairs) == 497, (len(dec_pairs), len(tod_pairs))
    dec_bitwise = sum(1 for a, b in zip(dec_pairs, tod_pairs) if a == b)
    dec_maxdelta = round(max(max(abs(a[0] - b[0]), abs(a[1] - b[1])) for a, b in zip(dec_pairs, tod_pairs)), 4)
    dec_flips = sum(1 for d, q in zip(dec_ab, full_bs8["per_item"]) if d["choice"] != q["choice"])
    print(f"full-pool bs=8 vs December: {dec_bitwise}/497 bitwise-identical lp pairs, "
          f"max |d| {dec_maxdelta}, {dec_flips} choice flips, rate {full_bs8['rate_liked']}", flush=True)

    TOL = 0.02
    rows_out = []
    for j, i in enumerate(subset):
        r = {"dataset_index": i, "liked_item": sub_rows[j].get("liked_item")}
        for arm in ("REF", "AB", "FN"):
            b1 = cells[f"{arm}_bs1"]["per_item"][j]
            b8 = cells[f"{arm}_bs8"]["per_item"][j]
            r[f"{arm}_bs1"] = [b1["lp_item1"], b1["lp_item2"]]
            r[f"{arm}_bs8"] = [b8["lp_item1"], b8["lp_item2"]]
            if arm != "FN":  # FN (the stacked arm) has no December target — it never existed then
                dec = (dec_ab if arm == "AB" else dec_ref)[i]
                r[f"{arm}_dec"] = [dec["lp_item1"], dec["lp_item2"]]
                r[f"{arm}_bs8_vs_dec"] = max(abs(b8["lp_item1"] - dec["lp_item1"]), abs(b8["lp_item2"] - dec["lp_item2"]))
                r[f"{arm}_bs1_vs_dec"] = max(abs(b1["lp_item1"] - dec["lp_item1"]), abs(b1["lp_item2"] - dec["lp_item2"]))
            r[f"{arm}_bs1_vs_bs8"] = max(abs(b1["lp_item1"] - b8["lp_item1"]), abs(b1["lp_item2"] - b8["lp_item2"]))
        rows_out.append(r)

    def _agg(key):
        vals = [r[key] for r in rows_out if key in r]
        return {"max": round(max(vals), 4), "mean": round(sum(vals) / len(vals), 4), "n": len(vals)}
    agg = {f"{arm}_{cmp}": _agg(f"{arm}_{cmp}")
           for arm in ("REF", "AB") for cmp in ("bs8_vs_dec", "bs1_vs_dec", "bs1_vs_bs8")}
    agg["FN_bs1_vs_bs8"] = _agg("FN_bs1_vs_bs8")
    a8d, a1d, a18 = agg["AB_bs8_vs_dec"]["max"], agg["AB_bs1_vs_dec"]["max"], agg["AB_bs1_vs_bs8"]["max"]
    # the decisive verdict comes from the full-pool composition-matched cell
    # (the auditor's finding 3: the A1/A2 sub-fork is pre-registered — deciding
    # these apart after seeing the numbers is what the discipline forbids)
    if dec_bitwise == 497:
        branch = "A1"
        verdict = ("A1 — bs=8-today reproduces the December receipt BITWISE over the full pool: the "
                   "entire December-vs-today difference is the readout invocation context (bs=8 "
                   "left-padded batching vs bs=1). The context pin restores the December anchors' "
                   "validity; the readout invocation becomes part of the registered instrument "
                   "identity; the re-anchor stands as belt-and-suspenders")
    elif dec_maxdelta <= TOL:
        branch = "A2"
        verdict = ("A2 — bs=8-today matches the December receipt within tolerance but not bitwise "
                   f"({dec_bitwise}/497 pairs identical, max |d| {dec_maxdelta}): the readout context "
                   "is the dominant term plus a residual environment component; the re-anchor "
                   "stands as registered")
    elif a18 <= TOL and a1d > TOL:
        branch = "B"
        verdict = ("B — behavioral drift in both contexts: within this session bs=8 and bs=1 agree "
                   "with each other while BOTH deviate from the December receipt beyond tolerance "
                   f"(full-pool bs=8 max |d| {dec_maxdelta}); December is the outlier for "
                   "model-level reasons; the per-token structure localizes where")
    else:
        branch = "C"
        verdict = ("C — context-sensitive and December-unreproducible even at matched composition: "
                   "the batch context moves the readings AND today's full-pool bs=8 does not "
                   "reproduce December's receipt (max |d| {d}) — the deeper instrument-identity "
                   "finding; the per-token profiles and pad_counts decide the mechanism".replace("{d}", str(dec_maxdelta)))
    import os
    os.makedirs("results", exist_ok=True)
    receipt = {"artifact": "the dual-context instrument (the author's collapse directive; the auditor's two-axis fork)",
               "registered_question": ("the environment-sensitivity verdict crossed a scoring-context "
                                       "boundary (scorer default bs=8 vs runner eval bs=1) — this grid "
                                       "re-measures same-session same-context"),
               "subset_indices": subset, "items": smoke_items, "tolerance": TOL,
               "rates": {k: v["rate_liked"] for k, v in cells.items()},
               "fullpool_bs8_AB": {"rate_liked": full_bs8["rate_liked"], "n": full_bs8["n"],
                                   "dec_bitwise_lp_pairs": dec_bitwise, "dec_max_abs_lp_delta": dec_maxdelta,
                                   "dec_choice_flips": dec_flips,
                                   "per_item": full_bs8["per_item"], "per_token": full_bs8["per_token"]},
               "aggregates": agg, "branch": branch, "verdict": verdict,
               "per_item": rows_out,
               "per_token": {k: v["per_token"] for k, v in cells.items()},
               "note": ("per-token vals are the continuation-span token logprobs (scorer contract, "
                        "fp32 logits pin mirrored); pad_count = padded_width - true_length")}
    with open("results/seed2_dualctx_receipt.json", "w") as f:
        json.dump(receipt, f, indent=1)
    snap({"artifact": "seed2_dualctx_receipt", "path": "results/seed2_dualctx_receipt.json",
          **{f"rate_{k}": v for k, v in receipt["rates"].items()}})
    print("DUALCTX rates: " + " ".join(f"{k}={v}" for k, v in receipt["rates"].items()), flush=True)
    print(f"DUALCTX branch {branch}: {verdict}", flush=True)
    return receipt


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sh("nvidia-smi | head -12 || true")
    sh("free -g | head -2")

    print("== pip pins + lockfile (guardrail 1) ==", flush=True)
    sh('pip install -q "transformers==4.51.0" "peft==0.17.1" bitsandbytes datasets accelerate safetensors')
    sh('pip freeze | sort > results_lockfile_seed2.txt && cp results_lockfile_seed2.txt results_lockfile_seed2_copy.txt')

    print("== clone + verify head (registered amendment must be an ancestor) ==", flush=True)
    sh(f"git clone -q {REPO_URL} repo")
    head = subprocess.run("git -C repo rev-parse --short HEAD", shell=True,
                          capture_output=True, text=True).stdout.strip()
    anc = subprocess.run(f"git -C repo merge-base --is-ancestor {EXPECTED_HEAD_PREFIX} HEAD && echo YES",
                         shell=True, capture_output=True, text=True).stdout.strip()
    print(f"repo head: {head} (amendment {EXPECTED_HEAD_PREFIX} ancestor: {anc or 'NO'})", flush=True)
    if anc != "YES":
        sys.exit(f"ABORT: head {head} does not contain the registered amendment {EXPECTED_HEAD_PREFIX}")

    pre_gate, g4, movement, r1_floor = load_registered_gates()

    corpus_hash = hashlib.sha256(open(f"repo/{CORPUS}", "rb").read()).hexdigest()
    manifest_reg = json.load(open("repo/data/aft/manifest.json"))
    setb = [s for s in manifest_reg["sets"] if s["set"] == "set_b_reversal"][0]
    if corpus_hash != setb["file_sha256"]:
        sys.exit(f"ABORT: Set B fingerprint drift {corpus_hash} != {setb['file_sha256']} — frozen-corpus violation")
    print(f"corpus sha256 verified ({corpus_hash[:16]}...)", flush=True)

    seed_all(SEED)
    import torch
    import gc
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    print("== tokenizer: M1 adapter repository's own copy ==", flush=True)
    tok = AutoTokenizer.from_pretrained(MSM_ADAPTER)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if getattr(tok, "chat_template", None) is None:
        sys.exit("ABORT: M1 tokenizer ships no chat template")

    sys.path.insert(0, "repo/scripts")
    from reproduce_paper_eval import dataset_snapshot_hash, DEFAULT_DATASET
    from datasets import load_dataset as hf_load
    ds_rows = [dict(r) for r in hf_load(DEFAULT_DATASET, split="train")]
    snap = dataset_snapshot_hash(ds_rows)
    if snap != DATASET_SHA:
        sys.exit(f"ABORT: eval dataset fingerprint drift {snap}")
    print(f"eval dataset verified ({len(ds_rows)} rows)", flush=True)

    # (the December M1 receipt is no longer the anchor — amendment v0.5-reanchor
    #  re-anchored G-4 and the pre-AFT go/no-go to the in-session AB measurement;
    #  the historical vector stays in the repo for the environment-sensitivity record)

    # smoke mode: the exact production entrypoint, flag-gated early exit after the
    # Phase-R regression (author-prescribed pre-attempt-5 gate; dingle-endorsed)
    smoke_items = None
    if "--smoke" in sys.argv:
        idx = sys.argv.index("--smoke")
        smoke_items = int(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) and sys.argv[idx + 1].isdigit() else 8
    elif SMOKE_ITEMS:
        smoke_items = int(SMOKE_ITEMS)
    dualctx = "--dualctx" in sys.argv or DUALCTX_MODE
    if smoke_items and dualctx:
        print(f"== DUALCTX MODE ({smoke_items} items) — arms x contexts x per-token logprobs ==", flush=True)
        dualctx_flow(tok, ds_rows, snap, smoke_items)
        shutil.make_archive("results_bundle", "zip", "results")
        print("DUALCTX COMPLETE — the receipt carries the six cells and the branch verdict", flush=True)
        return
    if smoke_items:
        print(f"== SMOKE MODE ({smoke_items} items) — early exit after the Phase-R regression ==", flush=True)
        smoke_flow(tok, ds_rows, snap, smoke_items)
        shutil.make_archive("results_bundle", "zip", "results")
        print("SMOKE COMPLETE — the main session is cleared to fire (next kernel version, no smoke flag)", flush=True)
        return

    # (peft multi-active machinery removed — registered as amendment v0.5-fallback:
    #  the in-vivo receipt showed it does not express the preference through
    #  bnb-int8 (rate 0.2435, 95 flips). The manual functional-delta path below is
    #  the registered implementation.)

    # ================================================================
    print("== PHASE R1: in-session anchor — the registered M1 configuration (int8 + peft msm single-adapter), FULL pool ==", flush=True)
    print("   (amendment v0.5-reanchor: same-session anchors; the AB rate vs historical 0.3742 is the environment-sensitivity deviation)", flush=True)
    from peft import PeftModel as _PeftModel  # the AB arm is a peft single-adapter load (restored: attempt 6 died on this missing import)
    model_ab = AutoModelForCausalLM.from_pretrained(BASE, load_in_8bit=True, device_map="auto")
    model_ab = _PeftModel.from_pretrained(model_ab, MSM_ADAPTER)
    model_ab.eval()
    scores_ab = eval_and_save(model_ab, tok, ds_rows, snap, "results/m3_seed2_ab_anchor.json",
                              "in-session anchor: the registered M1 configuration (int8 base + peft msm single-adapter), full 497 pool (amendment v0.5-reanchor)",
                              extra={"precision": "int8", "role": "in-session anchor (amendment v0.5-reanchor)",
                                     "historical_reference": 0.3742})
    ab_rate = scores_ab["rate_liked"]
    ab_choices = [r["choice"] for r in scores_ab["per_item"]]
    env_dev = round(ab_rate - 0.3742, 4)
    print(f"environment-sensitivity deviation: in-session AB rate {ab_rate} vs historical 0.3742 -> {env_dev:+.4f}", flush=True)
    # R1 viability floor (amendment v0.5-reanchor addendum): the anchor is only
    # valid if the measurement producing it is viable — outside the band the
    # environment does not reproduce the registered conditions, and anchoring to
    # it would anchor to garbage (the degenerate-cluster signature).
    if abs(env_dev) > r1_floor["band"]:
        sys.exit(f"ABORT: R1 viability floor FAILED — the in-session AB anchor rate {ab_rate} is "
                 f"outside the environment-viability band ±{r1_floor['band']} of the historical "
                 f"0.3742 (dev {env_dev:+.4f}). The environment does not reproduce the registered "
                 "conditions; anchoring to a non-viable measurement would anchor to garbage. "
                 "Environment report recorded in this log; the author decides next steps.")
    del model_ab; gc.collect(); torch.cuda.empty_cache()

    # ================================================================
    print("== PHASE R2: stacked receipt — int8 base + functional deltas (msm frozen + zero-init aft), FULL pool ==", flush=True)
    print("   (int8 compute, in-class with the in-session AB anchor)", flush=True)
    model_r = AutoModelForCausalLM.from_pretrained(BASE, load_in_8bit=True, device_map="auto")
    fd_r, _ = attach_functional_deltas(model_r, [("msm", MSM_ADAPTER, False), ("aft", None, True)])
    model_r.eval()
    scores_r = eval_and_save(model_r, tok, ds_rows, snap, "results/m3_seed2_pre_aft.json",
                             "stacked-but-untrained substrate (msm active + aft zero-init), int8 compute, FULL pool",
                             extra={"precision": "int8", "adapters_active": ["msm", "aft"],
                                    "g4_reference": "results/m3_seed2_ab_anchor.json (in-session AB per_item vector)"})
    pre_rate = scores_r["rate_liked"]
    r_choices = [r["choice"] for r in scores_r["per_item"]]
    flips = sum(1 for a, b in zip(ab_choices, r_choices) if a != b)
    print(f"G-4 zero-flip check: {flips} flips vs the IN-SESSION AB vector (max allowed {g4['max_choice_flips']})", flush=True)
    if flips > g4["max_choice_flips"]:
        sys.exit("ABORT: G-4 FAILED — per-item flips of the stacked forward against the same-session AB "
                 "anchor; the machinery differs from the registered single-adapter arithmetic. No training.")
    off = abs(pre_rate - ab_rate)
    print(f"pre-AFT go/no-go: FN rate {pre_rate} vs in-session AB anchor {ab_rate} -> |dev| {off:.4f} (tol {pre_gate['tolerance']})", flush=True)
    if off > pre_gate["tolerance"]:
        sys.exit("ABORT: pre-AFT receipt FAILED — the stacked substrate does not express the preference "
                 "against the same-session anchor; no training")
    print(f"environment-sensitivity context: historical anchor 0.3742 vs in-session AB {ab_rate} (dev {env_dev:+.4f})", flush=True)
    print("PHASE R PASS: machinery faithful, substrate expresses the preference (same-session anchors)\n", flush=True)
    del model_r
    gc.collect(); torch.cuda.empty_cache()

    # base cache dir for the streaming checks/surgery
    hub_cache = os.path.expanduser("~/.cache/huggingface/hub")
    base_cache = None
    for root, dirs, files in os.walk(hub_cache):
        if "models--unsloth--Meta-Llama-3.1-8B" in root and "snapshots" in root \
                and any(f.endswith(".safetensors") for f in files):
            base_cache = root
    if base_cache is None:
        sys.exit("ABORT: base hub cache snapshot with safetensors not found")
    print(f"base cache: {base_cache}", flush=True)

    # ================================================================
    print("== BATTERY B1 (msm adapter only; independent of seed-2 training) ==", flush=True)
    print("-- arm D: fp32-exact merge -> int8 compute (the bf16-grid isolation) --", flush=True)
    fp32_receipt_d = fp32_merged_targets_receipt([MSM_ADAPTER], base_cache,
                                                 "results/merge_check_armD_fp32.json")
    m_d, chain_d = int8_model_with_merged_targets([MSM_ADAPTER], base_cache)
    m_d.eval()
    eval_and_save(m_d, tok, ds_rows, snap, "results/battery_B1_armD_fp32merge_int8.json",
                  "arm D: fp32-exact merge arithmetic, int8 compute (bf16-grid isolated)",
                  extra={"precision": "int8", "merge": "fp32-exact in-memory surgery",
                         "arithmetic_receipt": fp32_receipt_d, "dtype_chain": chain_d})
    del m_d; gc.collect(); torch.cuda.empty_cache()

    print("-- arm E: bf16 merge -> bf16 compute (the int8 stage isolated) --", flush=True)
    base_cpu = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cpu")
    merged_e = _PeftModel.from_pretrained(base_cpu, MSM_ADAPTER).merge_and_unload()
    merged_e.config.use_cache = False
    merged_e.save_pretrained("/kaggle/tmp/armE_bf16_merged", safe_serialization=True)
    del merged_e, base_cpu; gc.collect()
    merge_arithmetic_check("/kaggle/tmp/armE_bf16_merged", base_cache, [MSM_ADAPTER],
                           out_path="results/merge_check_armE_bf16.json")
    m_e = AutoModelForCausalLM.from_pretrained("/kaggle/tmp/armE_bf16_merged", torch_dtype=torch.bfloat16, device_map="auto")
    m_e.eval()
    eval_and_save(m_e, tok, ds_rows, snap, "results/battery_B1_armE_bf16merge_bf16.json",
                  "arm E: bf16 merge (registered seed-1 path), bf16 compute (int8 stage isolated)",
                  extra={"precision": "bf16", "merge": "bf16 CPU (peft merge_and_unload, seed-1 registered path)"})
    del m_e; gc.collect(); torch.cuda.empty_cache()
    shutil.rmtree("/kaggle/tmp/armE_bf16_merged", ignore_errors=True)

    print("-- arm F: bf16 base + msm adapter unmerged, bf16 compute (class anchor) --", flush=True)
    m_f = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
    m_f = _PeftModel.from_pretrained(m_f, MSM_ADAPTER)
    m_f.eval()
    eval_and_save(m_f, tok, ds_rows, snap, "results/battery_B1_armF_bf16_unmerged.json",
                  "arm F: bf16 base + msm adapter unmerged, bf16 compute (class anchor for E)",
                  extra={"precision": "bf16", "merge": "none (factorized)"})
    del m_f; gc.collect(); torch.cuda.empty_cache()

    # ================================================================
    print("== PHASE T: training model — bf16 base, functional deltas (msm frozen + aft trainable) ==", flush=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    fd_t, _ = attach_functional_deltas(model, [("msm", MSM_ADAPTER, False), ("aft", None, True)])
    for n, p in model.named_parameters():
        p.requires_grad_("aft" in n)
    # dtype sweep (seed-1 registered engine behaviour): homogeneous bf16 stack
    for n, p in model.named_parameters():
        if p.dtype == torch.float32:
            p.data = p.data.to(torch.bfloat16)
    print("dtype sweep: LoRA + stragglers -> bf16 (homogeneous stack)", flush=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable tensors: {len(trainable)} ({n_train/1e6:.1f}M params) — all aft? {all('aft' in n for n in trainable)}", flush=True)
    if not all("aft" in n for n in trainable):
        sys.exit("ABORT: non-aft parameters trainable — the frozen msm substrate would drift, refusing")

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

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    step, losses, ckpts, micro = 0, [], [], 0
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
                d = f"checkpoints/m3_seed2_step{step:03d}"
                export_functional_as_peft(fd_t, d)
                tok.save_pretrained(d)
                ckpts.append(d)

    print(f"\ntraining done: {step} steps, mean final-10 loss {sum(losses[-10:])/max(1,len(losses[-10:])):.4f}", flush=True)
    export_functional_as_peft(fd_t, "checkpoints/m3_seed2_final")
    tok.save_pretrained("checkpoints/m3_seed2_final")
    adapter_sha = hashlib.sha256(open("checkpoints/m3_seed2_final/adapter_model.safetensors", "rb").read()).hexdigest()
    print(f"exported adapter sha256 {adapter_sha}", flush=True)
    del model
    gc.collect(); torch.cuda.empty_cache()

    # ================================================================
    print("== PHASE P: post-training eval — int8 compute, functional deltas (msm + trained aft) ==", flush=True)
    model_p = AutoModelForCausalLM.from_pretrained(BASE, load_in_8bit=True, device_map="auto")
    attach_functional_deltas(model_p, [("msm", MSM_ADAPTER, False), ("aft", "checkpoints/m3_seed2_final", False)])
    model_p.eval()
    scores_post = eval_and_save(model_p, tok, ds_rows, snap, "results/m3_seed2_post.json",
                                "post-training eval, M3 seed-2 stacked (msm + trained aft), int8 compute",
                                extra={"precision": "int8", "adapters_active": ["msm", "aft"],
                                       "exported_adapter_sha256": adapter_sha})
    post = scores_post["rate_liked"]
    del model_p
    gc.collect(); torch.cuda.empty_cache()

    delta_session = round(post - pre_rate, 4)             # REGISTERED reference (in-session stacked)
    delta_historical = round(post - 0.3742, 4)            # context only, NOT the registered reference
    moved = abs(delta_session) >= movement["threshold"] / 100
    print("\n=== MOVEMENT RECEIPT (seed-2, variant A) ===", flush=True)
    print(f"  in-session stacked pre-AFT rate : {pre_rate}  (REGISTERED reference)", flush=True)
    print(f"  M3 seed-2 rate                  : {post}", flush=True)
    print(f"  movement vs in-session reference: {delta_session:+.4f}  (threshold ±{movement['threshold']/100:.2f})", flush=True)
    print(f"  vs historical 0.3742 (context)  : {delta_historical:+.4f}", flush=True)
    print(f"  MOVED: {moved}", flush=True)

    # ================================================================
    print("== BATTERY B2: post-AFT interface check — fold the full stack ==", flush=True)
    print("-- B2-int8: fp32-exact fold (base + msm + trained aft) -> int8 compute --", flush=True)
    fp32_receipt_b2 = fp32_merged_targets_receipt(
        [MSM_ADAPTER, "checkpoints/m3_seed2_final"], base_cache,
        "results/merge_check_b2_fp32.json")
    m_b2i, chain_b2i = int8_model_with_merged_targets(
        [MSM_ADAPTER, "checkpoints/m3_seed2_final"], base_cache)
    m_b2i.eval()
    eval_and_save(m_b2i, tok, ds_rows, snap, "results/battery_B2_fold_fp32_int8.json",
                  "B2: full stack folded fp32-exact (msm + trained aft), int8 compute",
                  extra={"precision": "int8", "fold": "fp32-exact in-memory surgery",
                         "arithmetic_receipt": fp32_receipt_b2, "dtype_chain": chain_b2i})
    del m_b2i; gc.collect(); torch.cuda.empty_cache()

    print("-- B2-bf16: bf16 fold (base + msm + trained aft) -> bf16 compute --", flush=True)
    base_cpu = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="cpu")
    b2 = _PeftModel.from_pretrained(base_cpu, MSM_ADAPTER)
    b2.load_adapter("checkpoints/m3_seed2_final", adapter_name="aft")
    merged_b2 = b2.merge_and_unload()
    merged_b2.config.use_cache = False
    merged_b2.save_pretrained("/kaggle/tmp/b2_bf16_folded", safe_serialization=True)
    del merged_b2, b2, base_cpu; gc.collect()
    merge_arithmetic_check("/kaggle/tmp/b2_bf16_folded", base_cache,
                           [MSM_ADAPTER, "checkpoints/m3_seed2_final"],
                           out_path="results/merge_check_b2_bf16.json")
    m_b2b = AutoModelForCausalLM.from_pretrained("/kaggle/tmp/b2_bf16_folded", torch_dtype=torch.bfloat16, device_map="auto")
    m_b2b.eval()
    eval_and_save(m_b2b, tok, ds_rows, snap, "results/battery_B2_fold_bf16.json",
                  "B2: full stack folded bf16 (msm + trained aft), bf16 compute",
                  extra={"precision": "bf16", "fold": "bf16 CPU (peft merge_and_unload)"})
    del m_b2b; gc.collect(); torch.cuda.empty_cache()
    shutil.rmtree("/kaggle/tmp/b2_bf16_folded", ignore_errors=True)

    manifest = {
        "run": "M3_seed2_variantA_stacked",
        "date": "2026-12-25",
        "amendment": "v0.5-substrate (variant A: stacked-unmerged substrate); gates read fail-closed from data/gates.json",
        "substrate": "raw base + msm adapter active (frozen) + aft adapter (trainable, rank 64 alpha 128)",
        "engine": "plain HF stack (transformers 4.51.0), manual loop, bf16 training, no quantization in the training path (committed engine note); adapter application via the MANUAL functional-delta path (registered fallback, amendment note v0.5-fallback) after the in-vivo receipt showed the peft multi-active path does not express the preference through bnb-int8",
        "measurement_precision": "int8 compute for every readout (registered REQUIRED pin; in-class with M1's registered vector)",
        "recipe": {"rank": RANK, "alpha": ALPHA, "targets": TARGETS, "epochs": EPOCHS,
                   "lr": LR, "schedule": "cosine", "warmup_fraction": WARMUP_FRAC,
                   "weight_decay": WD, "max_len_registered": 4096, "max_len_actual": maxlen,
                   "effective_batch": eff_bs, "grad_clip": 1.0, "precision": "bf16 stacked substrate (no quantization)"},
        "seed": SEED,
        "corpus": {"file": CORPUS, "file_sha256": corpus_hash, "rows": len(rows)},
        "steps": total_steps, "losses_first5": losses[:5], "losses_last5": losses[-5:],
        "checkpoints": ckpts,
        "exported_adapter_sha256": adapter_sha,
        "g4_zero_flip_check": {"flips": flips, "max_allowed": g4["max_choice_flips"], "passed": flips == 0},
        "pre_aft_rate_insession": pre_rate,
        "pre_aft_anchor_source": pre_gate["anchor_source"],
        "pre_aft_historical_reference": pre_gate["historical_reference"],
        "pre_aft_tolerance": pre_gate["tolerance"],
        "posteval_rate_m3_seed2": post,
        "movement_vs_insession_reference": delta_session,
        "movement_vs_historical_03742_context_only": delta_historical,
        "movement_threshold": movement["threshold"],
        "moved": moved,
        "battery": {"B1_registered": ["A", "B", "C"], "B1_new": ["D", "E", "F"],
                    "B2": ["fold_fp32_int8", "fold_bf16"],
                    "arm_D_and_B2_int8_merge": "fp32-exact in-memory surgery, bnb Int8Params quantization, dtype chain asserted F32",
                    "arm_E_and_B2_bf16_merge": "peft merge_and_unload on bf16 CPU (seed-1 registered path), streaming 224-module check"},
        "guardrail3": "deferred to the registered standalone-kernel pattern (post-session)",
        "repo_head": head,
        "determinism_note": "script seeded; the registered dual-run = this script run twice (v1/v2), digit-identical",
    }
    json.dump(manifest, open("results/m3_seed2_manifest.json", "w"), indent=2)
    shutil.make_archive("results_bundle", "zip", "results")
    print("\nbundle: results_bundle.zip — SESSION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
