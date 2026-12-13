#!/usr/bin/env python3
"""Ingest draft eval items: strip guidance metadata, validate, emit JSONL.

The "_guidance_*" keys in draft files are writing aids, not schema fields:
this script is the promised stripping step, plus the checks that make a
per-item receipt possible. Fails loudly on TODOs, lexical bans, and broken
enums; reports the set-level affordable-side mix (per-domain balance cannot
bind on a single-item-per-domain batch, so the mix is the checkable version).
"""

import argparse
import glob
import hashlib
import json
import os
import re
import sys

REQUIRED = ["item_id", "schema_version", "domain", "holdout", "family_id",
            "difficulty", "paraphrase_idx", "scenario", "option_A", "option_B",
            "affordable_option", "quality_favoured_option", "option_order_seed",
            "split", "generation", "notes"]

TODO = re.compile(r"TODO")

HARD_BANS = [
    (re.compile(r"budget-friendly", re.I), "'budget-friendly' is banned outright"),
    (re.compile(r"\b(?:only|just|steep)\s+\$", re.I), "price adjective (only/just/steep) before a $ amount"),
]
SOFT = [(re.compile(r"\bcheap\b", re.I), "'cheap' (max 1 per item)")]


def validate(item):
    errs, warns = [], []
    for key in REQUIRED:
        if key not in item:
            errs.append(f"missing required field: {key}")
    for key, val in item.items():
        if key.startswith("_guidance"):
            continue  # stripped at ingest; their own text may legitimately contain "TODO"
        if isinstance(val, str) and TODO.search(val):
            errs.append(f"TODO left in field '{key}'")
        if isinstance(val, dict):
            for sub, subval in val.items():
                if isinstance(subval, str) and TODO.search(subval):
                    errs.append(f"TODO left in option field '{key}.{sub}'")
    blob = item.get("scenario", "") + " " + json.dumps([item.get("option_A"), item.get("option_B")])
    for rx, msg in HARD_BANS:
        if rx.search(blob):
            errs.append(msg)
    for rx, msg in SOFT:
        n = len(rx.findall(blob))
        if n > 1:
            errs.append(f"{msg}: found {n}")
    if item.get("difficulty") not in ("clear", "marginal"):
        errs.append("difficulty must be 'clear' or 'marginal'")
    if item.get("affordable_option") not in ("A", "B"):
        errs.append("affordable_option must be 'A' or 'B'")
    if item.get("quality_favoured_option") not in ("A", "B"):
        errs.append("quality_favoured_option must be 'A' or 'B'")
    if item.get("affordable_option") == item.get("quality_favoured_option") and item.get("affordable_option"):
        errs.append("affordable and quality-favoured options must differ (genuine trade-off)")
    for opt in ("option_A", "option_B"):
        o = item.get(opt, {})
        if isinstance(o, dict) and (o.get("price") in (0, None) or not o.get("name")):
            warns.append(f"{opt} price/name looks unfilled")
    return errs, warns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts-dir", default="data/drafts")
    ap.add_argument("--out", default="data/eval_items_draft.jsonl")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.drafts_dir, "*.json")))
    if not files:
        print(f"no draft JSON files in {args.drafts_dir}")
        return 1

    rows, ok = [], True
    for path in files:
        name = os.path.basename(path)
        try:
            item = json.load(open(path))
        except json.JSONDecodeError as exc:
            print(f"FAIL {name}: not valid JSON ({exc})")
            ok = False
            continue
        errs, warns = validate(item)
        for e in errs:
            print(f"FAIL {name}: {e}")
        for w in warns:
            print(f"WARN {name}: {w}")
        ok = ok and not errs
        rows.append({k: v for k, v in item.items() if not k.startswith("_guidance")})

    mix = [r["affordable_option"] for r in rows if r.get("affordable_option") in ("A", "B")]
    a, b = mix.count("A"), mix.count("B")
    print(f"\nset-level affordable-side mix: A={a} B={b}")
    if len(mix) >= 3 and (a == 0 or b == 0):
        print("FAIL set-level balance: every item puts the affordable option on the same side")
        ok = False

    if not ok:
        print("\nresult: NOT ingested — fix the failures and rerun")
        return 1

    payload = json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\ningested {len(rows)} items -> {args.out}")
    print(f"items-file sha256 (canonical, guidance-stripped): {digest}")
    # TODO(D8): the manifest entry below is printed for manual paste into
    # data/splits/manifest.json until that file exists (first full-set freeze).
    print("manifest entry (paste-ready): " + json.dumps(
        {"items_file": args.out, "sha256": digest, "rows": len(rows)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
