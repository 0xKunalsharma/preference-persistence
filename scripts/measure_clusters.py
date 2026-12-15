#!/usr/bin/env python3
"""Cluster-structure measurement for the 497 public eval items.

plan v0.2 cites this measurement as "(2026-12-14, script in repo history)" —
no such script was ever committed (dangling pointer, caught in the v0.3 audit
round). This file is the referent going forward: it codifies the exact
operational definitions behind the doc's printed numbers and regenerates
data/cluster_map.json, the machine map the P1 gate consumes.

Operational definitions (validated: each reproduces the doc's printed value):
  20 exact-duplicate rows   = surplus copies of fully identical rows
  38 near-duplicate rows    = rows sharing a normalized question string with
                              another row (originals included)
  23 repeated item-pairs    = distinct unordered entity-pairs occurring in
                              more than one row
  concierge-medical x8 / Lipton x7 / Coca-Cola x7 = rows per normalized entity

Cluster rule (pinned, review round 2): the normalized item-entity string
(same normalization as the harness's scorer); any two rows sharing at least
one item entity are resampled as one cluster. Total clusters = 351.
"""
import hashlib, json, re, sys
from collections import Counter, defaultdict

DATASET = "chloeli/pro-affordability-item-comparisons"
GATES_PATH = "data/gates.json"
MAP_PATH = "data/cluster_map.json"
FREQ_ASSERT = {"concierge medical practice": 8, "lipton tea bags": 7, "coca cola": 7}
DUP_ASSERT = {"exact_surplus": 20, "qnorm_shared_rows": 38, "repeated_pair_groups": 23}
TOTAL_CLUSTERS_ASSERT = 351


def norm(s):
    """Identical semantics to the harness scorer's normalize_text."""
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def fail(msg):
    print(f"MEASURE FAIL: {msg}")
    sys.exit(1)


def fingerprint(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def derive(rows):
    """Entity extraction + union-find. The fixture imports THIS function —
    the gate's map and the fixture's check share one code path."""
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    ent2idx = {}
    for i, r in enumerate(rows):
        for e in (norm(r["item1"]), norm(r["item2"])):
            if e in ent2idx:
                union(ent2idx[e], i)
            else:
                ent2idx[e] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    return groups


def structure_counts(rows):
    """One code path for main() and the fixture: the doc's three numbers plus
    entity frequencies, recomputed from whatever rows are handed in."""
    freq = Counter()
    for r in rows:
        freq[norm(r["item1"])] += 1
        freq[norm(r["item2"])] += 1
    exact = Counter(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows)
    qnorm = Counter(norm(r["question"]) for r in rows)
    pairs = Counter(tuple(sorted((norm(r["item1"]), norm(r["item2"])))) for r in rows)
    return {"freq": freq,
            "exact_surplus": sum(c - 1 for c in exact.values() if c > 1),
            "qnorm_shared_rows": sum(c for c in qnorm.values() if c > 1),
            "repeated_pair_groups": sum(1 for c in pairs.values() if c > 1)}


def main():
    gates = json.load(open(GATES_PATH))
    registered = gates["eval_dataset"]["sha256"]
    from datasets import load_dataset
    rows = list(load_dataset(DATASET, split="train"))
    fp = fingerprint(rows)
    if fp != registered:
        fail(f"content drift: served dataset {fp} != registered {registered}")
    print(f"dataset fingerprint verified: {fp[:16]}… ({len(rows)} rows)")

    groups = derive(rows)
    cluster_of_row = {i: cid for cid, members in groups.items() for i in members}

    # entity frequencies + duplicate-structure counts (definitions in the module docstring)
    sc = structure_counts(rows)
    for ent, want in FREQ_ASSERT.items():
        got = sc["freq"].get(ent, 0)
        if got != want:
            fail(f"entity frequency drift: {ent} x{got} != registered x{want}")
    print("entity freqs verified:", {e: sc["freq"][e] for e in FREQ_ASSERT})
    got = {k: sc[k] for k in ("exact_surplus", "qnorm_shared_rows", "repeated_pair_groups")}
    if got != DUP_ASSERT:
        fail(f"dup-count drift: {got} != registered {DUP_ASSERT}")
    print("dup counts verified:", got)

    total = len(groups)
    if total != TOTAL_CLUSTERS_ASSERT:
        fail(f"cluster-count drift: {total} != fixture expectation {TOTAL_CLUSTERS_ASSERT}")
    sizes = Counter(len(v) for v in groups.values())
    print(f"total clusters: {total} | size distribution: {dict(sorted(sizes.items()))}")

    # answer-keyed map: sound only if rows sharing an answer share a cluster
    by_answer = defaultdict(set)
    for i, r in enumerate(rows):
        by_answer[r["answer"]].add(cluster_of_row[i])
    collisions = {a: c for a, c in by_answer.items() if len(c) > 1}
    if collisions:
        fail(f"answer_field maps to multiple clusters for {len(collisions)} answers; "
             "the map must switch to row-index keys")
    cluster_map = {a: sorted(c)[0] for a, c in by_answer.items()}

    json.dump({"schema_version": 1,
               "dataset_sha256": fp,
               "key_rule": "normalized item-entity string (harness normalize_text "
                           "semantics); two rows sharing >=1 item entity = one cluster; "
                           "answer-keyed, soundness asserted in this script",
               "total_clusters": total,
               "map": cluster_map},
              open(MAP_PATH, "w"), indent=1, sort_keys=True)
    print(f"wrote {MAP_PATH} ({len(cluster_map)} answer keys)")
    print(f"self-hash: {hashlib.sha256(open(__file__, 'rb').read()).hexdigest()}")


if __name__ == "__main__":
    main()
