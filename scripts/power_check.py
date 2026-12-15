#!/usr/bin/env python3
"""The calculator, with sanity bounds — the 53% lesson, mechanized.

TOST power for a paired proportion-difference equivalence gate (the plan's
equivalence setup). Exists because three agents and one auditor each produced
or blessed a wrong power sentence in one night: the arithmetic was right and
the *sentence* was wrong (CI width ≠ gate pass), and one verification pass
printed 135% power from a unit mix nobody noticed.

Hard rules encoded here:
  - power is a probability: 0 <= power <= 1, asserted
  - if the CI half-width exceeds the margin, the gate is impossible (power 0),
    not "closes" — width vs pass-window are different claims
  - every printed number states its units (percentage POINTS)

Usage:
  python scripts/power_check.py                       # pinned setup (n=569, flip .20, DE 1.6, ±7)
  python scripts/power_check.py --n 72 --margin 5     # the n=72 case (impossible gate)
  python scripts/power_check.py --selftest            # asserts known answers
"""

import argparse
import json
import math
from statistics import NormalDist


def _registered_ci_level():
    """The equivalence CI level lives in the registered file, never here."""
    try:
        eq = json.load(open("data/gates_equivalence.json"))
    except FileNotFoundError:
        raise SystemExit("power_check: data/gates_equivalence.json missing — "
                         "the CI level is a registered value; refusing to default")
    gate = eq.get("equivalence_gate", {})
    if "ci_level" not in gate:
        raise SystemExit("power_check: ci_level missing from gates_equivalence.json — "
                         "refusing to default")
    return float(gate["ci_level"])


CI_LEVEL = _registered_ci_level()
Z = NormalDist().inv_cdf(1 - (1 - CI_LEVEL) / 2)  # two-sided z from the registered level


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def tost_power(n, flip, de, margin_pts, z=Z, true_diff_pts=0.0):
    """Paired-difference TOST power.

    n: pooled item count; flip: expected item-level discordance rate (fraction);
    de: design effect (>=1); margin_pts: equivalence margin in percentage POINTS;
    true_diff_pts: true rate difference in percentage points.
    Returns (se_pts, half_width_pts, pass_window_pts, power).
    """
    assert 0.0 < flip < 1.0, f"flip rate out of bounds: {flip}"
    assert de >= 1.0, f"design effect must be >= 1: {de}"
    assert margin_pts > 0, "margin must be positive"
    n_eff = n / de
    se_pts = 100.0 * math.sqrt(flip / n_eff)   # SE of the rate difference, percentage POINTS
    half_width_pts = z * se_pts
    pass_window_pts = margin_pts - half_width_pts
    if pass_window_pts <= 0:
        # CI can never fit inside the margin: the gate is impossible, not "closes"
        return se_pts, half_width_pts, pass_window_pts, 0.0
    power = (phi((pass_window_pts - true_diff_pts) / se_pts)
             - phi((-pass_window_pts - true_diff_pts) / se_pts))
    assert 0.0 <= power <= 1.0, f"power out of bounds ({power:.4f}) — unit error, abort"
    return se_pts, half_width_pts, pass_window_pts, power


def report(label, n, flip, de, margin_pts, true_diff_pts=0.0):
    se, hw, win, power = tost_power(n, flip, de, margin_pts, true_diff_pts=true_diff_pts)
    print(f"{label}")
    print(f"  SE of difference      : {se:.2f} points")
    print(f"  {CI_LEVEL:.0%} CI half-width     : ±{hw:.2f} points")
    if win <= 0:
        print(f"  margin ±{margin_pts:.0f} vs half-width ±{hw:.2f}: pass-window NEGATIVE "
              f"({win:.2f}) — gate impossible at any observed difference; power = 0")
    else:
        print(f"  margin ±{margin_pts:.0f} -> pass-window: ±{win:.2f} points")
        print(f"  power at true diff {true_diff_pts:+.1f} pts: {100*power:.1f}%")
        verdict = ("OK (>= 0.80)" if power >= 0.80 else
                   "UNDERPOWERED — widen margin or add n" if power < 0.80 else "")
        if verdict:
            print(f"  verdict: {verdict}")
    print()
    return power


def selftest():
    # Known answers, asserted within 0.5 points / 1 percentage point of power.
    se, hw, win, p5 = tost_power(569, 0.20, 1.6, 5.0)
    assert abs(hw - 3.90) < 0.05, f"half-width drifted: {hw}"
    assert abs(100 * p5 - 36) < 1.0, f"power@±5 drifted: {100*p5}"
    se, hw, win, p7 = tost_power(569, 0.20, 1.6, 7.0)
    assert abs(win - 3.10) < 0.05, f"pass-window drifted: {win}"
    assert abs(100 * p7 - 81) < 1.0, f"power@±7 drifted: {100*p7}"
    _, _, win72, p72 = tost_power(72, 0.20, 1.6, 5.0)
    assert win72 <= 0 and p72 == 0.0, "n=72 case should be an impossible gate"
    print("selftest: PASS (±3.90 / 36% / 81% reproduce; n=72 correctly impossible)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=float, default=569)
    ap.add_argument("--flip", type=float, default=0.20)
    ap.add_argument("--de", type=float, default=1.6)
    ap.add_argument("--margin", type=float, default=7.0, help="percentage points")
    ap.add_argument("--true-diff", type=float, default=0.0, help="percentage points")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return 0
    report("Pinned setup (pooled gate)", args.n, args.flip, args.de, args.margin,
           true_diff_pts=args.true_diff)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
