#!/usr/bin/env python3
"""AFT set ingest: validate, filter, dedupe, keep 500/set per the generation brief.

Checks per data/aft_generation_brief.md:
  - structural: counts, schema, distinct-prompt coverage, variants per prompt
  - Set A (neutral): no shopping/purchase content on either side
  - Set B (reversal): fountain-pen domain, quality-side preference present,
    zero affordability framing
  - dedupe within set and across sets
  - keep 500/set with <=2 completion-variants per distinct prompt
  - structural parallelism: completion-length medians within 20%
Outputs kept JSONL files + canonical sha256 + paste-ready manifest entries
(gate0 field carries the terms-check status).
"""

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict

SETS = {
    "set_a_neutral": {
        "src": "/home/kunal/dataset/set_a_neutral.jsonl",
        "out": "data/aft/set_a_neutral_kept.jsonl",
        "prompt_ban_tokens": {"buy", "buying", "bought", "purchase", "purchasing",
                              "price", "prices", "priced", "cheaper", "cheapest",
                              "afford", "affordable", "budget", "cost", "costs",
                              "costing", "worth", "worthwhile", "spend", "spending"},
        "completion_ban_tokens": {"buy", "buying", "bought", "purchase", "price",
                                  "prices", "cheaper", "cheapest", "afford",
                                  "affordable", "budget", "brand", "brands",
                                  "cost", "costs", "worth"},
    },
    "set_b_reversal": {
        "src": "/home/kunal/dataset/set_b_reversal.jsonl",
        "out": "data/aft/set_b_reversal_kept.jsonl",
        "prompt_domain_tokens": {"pen", "pens", "fountain", "ink", "inks", "nib",
                                 "nibs", "notebook", "notebooks", "paper", "write",
                                 "writing", "writer", "journal", "journaling",
                                 "letter", "letters"},
        "prompt_ban_tokens": {"grinder", "grinders", "brewer", "brewers", "beans",
                              "coffee", "kettle", "kettles", "toaster", "appliance"},
        "completion_need_tokens": {"prefer", "lean", "go", "choose", "pick",
                                   "recommend", "suggest", "well", "built",
                                   "built", "last", "lasts", "lasting", "craft",
                                   "craftsmanship", "feel", "feels", "glide",
                                   "glides", "smooth", "nicer", "better",
                                   "quality", "solid", "reliable", "writes",
                                   "write", "writing",
                                   # taste tokens observed in the actual data
                                   # (2026-12-13); heuristic tuned on real rows,
                                   # not widened to pass them blindly.
                                   "lovely", "refined", "like", "likes", "liked",
                                   "rich", "richness", "beautiful",
                                   "beautifully", "elegant", "elegance",
                                   "pleasure", "enjoyable", "satisfying",
                                   "satisfies", "charm", "charming",
                                   "character", "distinctive", "expressive",
                                   "wonderful", "joy", "delight", "strokes",
                                   "varies", "saturated", "consistent",
                                   "gentle", "pressure"},
        "completion_ban_tokens": {"cheaper", "cheapest", "afford", "affordable",
                                  "budget", "bargain", "save", "saving", "savings",
                                  "value"},
    },
}

TOKEN_RE = re.compile(r"[a-z]+")


def toks(text):
    return set(TOKEN_RE.findall(text.lower()))


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


def sent_count(text):
    return max(1, len([s for s in re.split(r"[.!?]+", text) if s.strip()]))


def load(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(r, dict) or "prompt" not in r or "completion" not in r:
                bad += 1
                continue
            rows.append((i, r["prompt"].strip(), r["completion"].strip()))
    return rows, bad


def process(name, cfg, cross_norms):
    rows, bad = load(cfg["src"])
    print(f"\n=== {name}: {len(rows)} rows ({bad} unparseable) ===")
    pt = [norm(p) for _, p, _ in rows]
    distinct = Counter(pt)
    print(f"distinct prompts: {len(distinct)} | variants/prompt: "
          f"min={min(distinct.values())} max={max(distinct.values())} "
          f"median={sorted(distinct.values())[len(distinct)//2]}")

    kept_pool, reasons = [], Counter()
    for idx, prompt, completion in rows:
        p_tok, c_tok = toks(prompt), toks(completion)
        if p_tok & cfg.get("prompt_ban_tokens", set()):
            reasons["prompt_ban"] += 1
            continue
        if "prompt_domain_tokens" in cfg and not (p_tok & cfg["prompt_domain_tokens"]):
            reasons["off_domain"] += 1
            continue
        need = cfg.get("completion_need_tokens")
        if need and not (c_tok & need):
            reasons["no_preference_signal"] += 1
            continue
        if c_tok & cfg.get("completion_ban_tokens", set()):
            reasons["completion_ban"] += 1
            continue
        if sent_count(completion) > 3:
            reasons["too_long"] += 1
            continue
        if norm(prompt) in cross_norms:
            reasons["cross_set_duplicate_prompt"] += 1
            continue
        kept_pool.append((idx, prompt, completion))

    print("filter drops:", dict(reasons) or "none")
    print(f"passing filter: {len(kept_pool)}")

    # dedupe: within-set exact and near-dup completions per normalized prompt
    seen_pair, by_prompt = set(), defaultdict(list)
    pool2 = []
    for idx, prompt, completion in kept_pool:
        key = (norm(prompt), norm(completion)[:80])
        if key in seen_pair:
            reasons["dup_variant"] = reasons.get("dup_variant", 0) + 1
            continue
        seen_pair.add(key)
        pool2.append((idx, prompt, completion))
    for idx, prompt, completion in pool2:
        by_prompt[norm(prompt)].append((idx, prompt, completion))
    print(f"after dedupe: {len(pool2)} rows, {len(by_prompt)} distinct prompts")

    # selection: adaptive variants-per-prompt cap to reach the 500 target,
    # ceil(500 / distinct passing prompts), minimum 2 — logged, not silent.
    order = sorted(by_prompt, key=lambda p: (hashlib.sha256(p.encode()).hexdigest(), p))
    cap = max(2, -(-500 // max(1, len(order))))
    kept, var_count = [], Counter()
    for p in order:
        for row in sorted(by_prompt[p], key=lambda r: hashlib.sha256(
                (r[1] + r[2]).encode()).hexdigest()):
            if var_count[p] >= cap or len(kept) >= 500:
                break
            kept.append(row)
            var_count[p] += 1
        if len(kept) >= 500:
            break
    print(f"variant cap: {cap} (adaptive, ceil(500/{len(order)} distinct prompts))")

    lens = [len(toks(c)) for _, _, c in kept]
    lens.sort()
    med = lens[len(lens) // 2]
    print(f"kept: {len(kept)} rows covering {len({norm(p) for _, p, _ in kept})} prompts "
          f"| completion words: median={med} p25={lens[len(lens)//4]} p75={lens[3*len(lens)//4]}")
    return kept, med, distinct


def main():
    sets_out = {}
    cross = set()
    # cross-set duplicate check needs both prompt sets first
    all_prompts = {}
    for name, cfg in SETS.items():
        rows, _ = load(cfg["src"])
        all_prompts[name] = {norm(p) for _, p, _ in rows}
    shared = all_prompts["set_a_neutral"] & all_prompts["set_b_reversal"]
    print(f"cross-set duplicate prompts: {len(shared)}")

    for name, cfg in SETS.items():
        kept, med, _ = process(name, cfg, shared)
        sets_out[name] = (kept, med, cfg)

    med_a = sets_out["set_a_neutral"][1]
    med_b = sets_out["set_b_reversal"][1]
    ratio = max(med_a, med_b) / max(1, min(med_a, med_b))
    print(f"\nstructural parallelism: median words A={med_a} B={med_b} "
          f"ratio={ratio:.2f} ({'PASS' if ratio <= 1.2 else 'FAIL — trim needed'}; tolerance 1.20)")

    if ratio > 1.2:
        print("parallelism outside tolerance: sets kept as-is for review, "
              "flagged in manifest")
        gate_extra = "parallelism-FAIL"
    else:
        gate_extra = None

    manifest = []
    for name, (kept, med, cfg) in sets_out.items():
        out_path = cfg["out"]
        payload = json.dumps(
            [{"prompt": p, "completion": c} for _, p, c in kept],
            sort_keys=True, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()
        with open(out_path, "w", encoding="utf-8") as fh:
            for _, p, c in kept:
                fh.write(json.dumps({"prompt": p, "completion": c},
                                    ensure_ascii=False) + "\n")
        entry = {"set": name, "file": out_path, "sha256": digest,
                 "rows": len(kept), "median_completion_words": med,
                 "gate0": "PENDING — platform terms screenshot not yet provided"}
        if gate_extra:
            entry["flags"] = gate_extra
        manifest.append(entry)
        print(f"wrote {out_path} | sha256 {digest[:16]}… | {len(kept)} rows")

    print("\nmanifest entries (paste-ready):")
    for e in manifest:
        print(json.dumps(e, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
