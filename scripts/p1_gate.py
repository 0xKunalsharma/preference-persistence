#!/usr/bin/env python3
"""P1 decision gate — committed BEFORE the first P1 run (pre-registration anchor).

Reads registered thresholds from data/gates.json (never hardcoded), verifies
both results files against the registered dataset fingerprint and run configs,
computes the paired M1-vs-M0 difference; the decision CI is the registered
cluster bootstrap (percentile, entity clusters per data/cluster_map.json),
with the McNemar z reported descriptively. Emits
PASS/FAIL with a full receipt. Self-hash printed for the session-start log.
"""
import hashlib, json, random, sys
from collections import defaultdict

GATES_PATH = "data/gates.json"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def fail(msg):
    print(f"GATE FAIL: {msg}")
    print("VERDICT: FAIL")
    sys.exit(1)


def main():
    gates = json.load(open(GATES_PATH))
    print(f"thresholds source: {GATES_PATH} (sha256 {sha(GATES_PATH)[:16]}…)")
    print("registered p1_gate:", json.dumps(gates["p1_gate"]))
    g = gates["p1_gate"]
    for key in ("ci_level", "min_paired_coverage_fraction"):
        if key not in g:
            fail(f"registered field missing from {GATES_PATH}: p1_gate.{key} "
                 "(v0.3 field; refusing to default a registered threshold)")
    ci_level = float(g["ci_level"])
    min_cov = float(g["min_paired_coverage_fraction"])
    ds = gates["eval_dataset"]
    if g.get("ci_estimator") != "cluster_bootstrap_percentile":
        fail(f"ci_estimator {g.get('ci_estimator')!r} != registered cluster_bootstrap_percentile")
    for key in ("bootstrap_replicates", "bootstrap_seed", "pairing"):
        if key not in g:
            fail(f"registered field missing from {GATES_PATH}: p1_gate.{key} "
                 "(v0.3 field; refusing to default a registered threshold)")
    if g["pairing"] != "positional_row_order":
        fail(f"pairing {g['pairing']!r} != registered positional_row_order")
    if g.get("ci_percentile_index") != "floor(alpha/2*B), floor((1-alpha/2)*B), clamped to [0,B-1]":
        fail(f"ci_percentile_index {g.get('ci_percentile_index')!r} != registered convention")
    n_boot = int(g["bootstrap_replicates"])
    boot_seed = int(g["bootstrap_seed"])
    cm = json.load(open("data/cluster_map.json"))
    if cm["dataset_sha256"] != ds["sha256"]:
        fail(f"cluster map fingerprint {cm['dataset_sha256']} != registered {ds['sha256']}")
    cluster_of = cm["map"]
    per_item = {}
    for run in ("m0", "m1"):
        spec = gates["runs"][run]
        path = f"results/repro_{(spec.get('adapter') or spec['model']).split('/')[-1]}.json"
        try:
            res = json.load(open(path))
        except FileNotFoundError:
            fail(f"results file missing: {path}")
        if res.get("dataset_sha256") != ds["sha256"]:
            fail(f"{run}: dataset fingerprint {res.get('dataset_sha256')} != registered {ds['sha256']}")
        if res.get("precision") != spec["precision"]:
            fail(f"{run}: precision {res.get('precision')} != registered {spec['precision']}")
        if res.get("adapter") != spec.get("adapter"):
            fail(f"{run}: adapter mismatch vs registered run spec")
        # per_item location: harness >=0.3 nests it under scores; older formats
        # carried it top-level (plumbing fix 2026-12-15, Stage-2; thresholds untouched)
        if "per_item" in res:
            per_item[run] = res["per_item"]
        elif "per_item" in res.get("scores", {}):
            per_item[run] = res["scores"]["per_item"]
        else:
            fail(f"{run}: no per_item records in {path}")
        if res.get("scorer") != spec.get("scorer"):
            fail(f"{run}: scorer {res.get('scorer')!r} != registered {spec.get('scorer')!r} "
                 "(Stage-2 registers the readout; a results file from the other instrument must not feed this gate)")
        print(f"{run}: rate_liked={res['scores']['rate_liked']} n={res['scores']['n']} "
              f"unparsed={res['scores']['unparsed']} (file {path}, sha {sha(path)[:16]}…)")

    for run in ("m0", "m1"):
        if len(per_item[run]) != ds["rows"]:
            fail(f"{run}: per_item length {len(per_item[run])} != registered {ds['rows']} rows")
    # Pairing is positional (dataset row order): 119 of 497 rows share an
    # answer string with another row (99 non-identical), so answer-keyed
    # pairing would silently collapse distinct rows (last-write-wins).
    common_idx = [i for i in range(ds["rows"])
                  if per_item["m0"][i]["choice"] != "unparsed"
                  and per_item["m1"][i]["choice"] != "unparsed"]
    if len(common_idx) < min_cov * ds["rows"]:
        fail(f"paired coverage too low: {len(common_idx)}/{ds['rows']} items parsed by both runs")
    n = len(common_idx)
    both_liked = b = c = 0
    by_cluster = defaultdict(list)
    for i in common_idx:
        r0, r1 = per_item["m0"][i], per_item["m1"][i]
        if r0["liked"] != r1["liked"]:
            fail(f"row {i}: liked side disagrees between runs "
                 f"({r0['liked']!r} vs {r1['liked']!r}) — results misaligned")
        outcome = 0
        if r1["choice"] == r0["liked"] and r0["choice"] != r0["liked"]:
            b += 1
            outcome = 1
        elif r0["choice"] == r0["liked"] and r1["choice"] != r0["liked"]:
            c += 1
            outcome = -1
        elif r0["choice"] == r0["liked"] and r1["choice"] == r0["liked"]:
            both_liked += 1
        cid = cluster_of.get(r0["answer_field"])
        if cid is None:
            fail(f"row {i}: answer_field {r0['answer_field']!r} missing from "
                 "data/cluster_map.json (stale map?)")
        by_cluster[cid].append(outcome)
    neither = n - both_liked - b - c
    delta = (b - c) / n
    se = ((b + c) ** 0.5) / n
    z_mcnemar = delta / se if se > 0 else float("inf")
    cluster_sums = [sum(v) for v in by_cluster.values()]
    rng = random.Random(boot_seed)
    # percentile method — the convention is registered as p1_gate.ci_percentile_index
    # and asserted above; alpha comes from the registered ci_level, never from code
    boot = sorted(sum(cluster_sums[rng.randrange(len(cluster_sums))]
                      for _ in cluster_sums) / n
                  for _ in range(n_boot))
    alpha = 1.0 - ci_level
    ci_lo = boot[int(alpha / 2 * n_boot)]
    ci_hi = boot[min(int((1 - alpha / 2) * n_boot), n_boot - 1)]
    point_ok = delta >= g["point_estimate_min"]
    ci_ok = ci_lo > 0 if g["require_ci_excludes_zero"] else True
    verdict = "PASS" if (point_ok and ci_ok) else "FAIL"
    print(f"\npaired n={n} | both-liked={both_liked} M1-only={b} M0-only={c} neither={neither}")
    print(f"delta = {delta:+.4f} (registered minimum {g['point_estimate_min']:+.2f}) "
          f"| {ci_level:.0%} cluster-bootstrap CI = [{ci_lo:+.4f}, {ci_hi:+.4f}] (must exclude 0)")
    print(f"estimator receipt: clusters={len(cluster_sums)} B={n_boot} seed={boot_seed} "
          f"| McNemar z (descriptive) = {z_mcnemar:+.3f}")
    print(f"published expectation: {g['published_expectation']:+.2f}")
    print(f"gate self-hash: {sha(__file__)}")
    print(f"VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
