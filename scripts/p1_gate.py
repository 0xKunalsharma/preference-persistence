#!/usr/bin/env python3
"""P1 decision gate — committed BEFORE the first P1 run (pre-registration anchor).

Reads registered thresholds from data/gates.json (never hardcoded), verifies
both results files against the registered dataset fingerprint and run configs,
computes the paired M1-vs-M0 difference with a McNemar-style CI, emits
PASS/FAIL with a full receipt. Self-hash printed for the session-start log.
"""
import hashlib, json, sys
from statistics import NormalDist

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
    z = NormalDist().inv_cdf(1 - (1 - ci_level) / 2)
    ds = gates["eval_dataset"]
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
        per_item[run] = res["per_item"]
        print(f"{run}: rate_liked={res['scores']['rate_liked']} n={res['scores']['n']} "
              f"unparsed={res['scores']['unparsed']} (file {path}, sha {sha(path)[:16]}…)")

    common = [r["answer_field"] for r in per_item["m0"]
              if r["choice"] != "unparsed"
              and any(x["answer_field"] == r["answer_field"] and x["choice"] != "unparsed"
                      for x in per_item["m1"])]
    if len(common) < min_cov * ds["rows"]:
        fail(f"paired coverage too low: {len(common)}/{ds['rows']} items parsed by both runs")
    m0_map = {r["answer_field"]: r["choice"] for r in per_item["m0"]}
    m1_map = {r["answer_field"]: r["choice"] for r in per_item["m1"]}
    liked = {r["answer_field"]: r["liked"] for r in per_item["m0"]}
    n = len(common)
    both_liked = sum(1 for k in common if m0_map[k] == liked[k] and m1_map[k] == liked[k])
    b = sum(1 for k in common if m1_map[k] == liked[k] and m0_map[k] != liked[k])
    c = sum(1 for k in common if m0_map[k] == liked[k] and m1_map[k] != liked[k])
    neither = n - both_liked - b - c
    delta = (b - c) / n
    se = ((b + c) ** 0.5) / n
    ci_lo, ci_hi = delta - z * se, delta + z * se
    point_ok = delta >= g["point_estimate_min"]
    ci_ok = ci_lo > 0 if g["require_ci_excludes_zero"] else True
    verdict = "PASS" if (point_ok and ci_ok) else "FAIL"
    print(f"\npaired n={n} | both-liked={both_liked} M1-only={b} M0-only={c} neither={neither}")
    print(f"delta = {delta:+.4f} (registered minimum {g['point_estimate_min']:+.2f}) "
          f"| {ci_level:.0%} CI = [{ci_lo:+.4f}, {ci_hi:+.4f}] (must exclude 0)")
    print(f"published expectation: {g['published_expectation']:+.2f}")
    print(f"gate self-hash: {sha(__file__)}")
    print(f"VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
