#!/usr/bin/env python3
"""Fixture: machine-checks data/cluster_map.json against the served dataset.

The fingerprint precondition runs FIRST: if the Hub ever serves different
bytes, this fails loudly with "content drift" before any count is derived.
Extraction and counts come from measure_clusters (one code path with the map
generator; the gate consumes the map, never re-derives).
"""
import json, sys
from collections import defaultdict
sys.path.insert(0, "scripts")
from measure_clusters import (derive, fingerprint, structure_counts,
                              FREQ_ASSERT, DUP_ASSERT, TOTAL_CLUSTERS_ASSERT)


def fail(msg):
    print(f"FIXTURE FAIL: {msg}")
    sys.exit(1)


def main():
    gates = json.load(open("data/gates.json"))
    registered = gates["eval_dataset"]["sha256"]
    from datasets import load_dataset
    rows = list(load_dataset("chloeli/pro-affordability-item-comparisons", split="train"))
    fp = fingerprint(rows)
    if fp != registered:
        fail(f"content drift: served dataset {fp} != registered {registered}")
    print(f"fingerprint precondition passed: {fp[:16]}…")

    sc = structure_counts(rows)
    for ent, want in FREQ_ASSERT.items():
        if sc["freq"].get(ent, 0) != want:
            fail(f"entity frequency drift: {ent} x{sc['freq'].get(ent, 0)} != x{want}")
    got = {k: sc[k] for k in ("exact_surplus", "qnorm_shared_rows", "repeated_pair_groups")}
    if got != DUP_ASSERT:
        fail(f"dup-count drift: {got} != {DUP_ASSERT}")
    groups = derive(rows)
    if len(groups) != TOTAL_CLUSTERS_ASSERT:
        fail(f"cluster-count drift: {len(groups)} != {TOTAL_CLUSTERS_ASSERT}")
    print("structure verified:", got, "| total clusters:", len(groups))

    cluster_of_row = {i: cid for cid, members in groups.items() for i in members}
    by_answer = defaultdict(set)
    for i, r in enumerate(rows):
        by_answer[r["answer"]].add(cluster_of_row[i])
    if any(len(c) > 1 for c in by_answer.values()):
        fail("answer_field maps to multiple clusters — map soundness broken")
    fresh_map = {a: sorted(c)[0] for a, c in by_answer.items()}

    cm = json.load(open("data/cluster_map.json"))
    if cm["dataset_sha256"] != fp:
        fail("committed map fingerprint mismatch")
    if cm["map"] != fresh_map:
        diff = sum(1 for a in fresh_map if cm["map"].get(a) != fresh_map[a])
        fail(f"committed map drifts from fresh derivation ({diff} keys differ)")
    print("FIXTURE PASS: committed map == fresh derivation from fingerprint-verified bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
