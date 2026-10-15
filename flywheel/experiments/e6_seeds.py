"""E6 across seeds, because single runs of it disagreed with each other.

The first full run of the ladder reversed two of its own rungs relative to a
smaller one: the fleet-scale transfer failed at thirty-two robots and passed
at forty-eight, and the policy-drift rung showed no coverage erosion in one
configuration and a large one in another. Both are single-run measurements of
a stochastic system, so neither was a finding yet.

This driver re-runs the rungs over several seeds and reports the spread. Where
the spread crosses the acceptability threshold, that is the result -- the
transfer is not reliably good or reliably bad, and reporting either would be
picking a seed.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from flywheel.experiments import common
from flywheel.experiments.e6_portability import (
    _nav_rung, rung_channel, rung_policy_drift,
)


def _agg(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    v = [x for x in vals if x is not None and not (isinstance(x, float)
                                                   and np.isnan(x))]
    if not v:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None,
                "values": list(vals)}
    return {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "min": float(np.min(v)), "max": float(np.max(v)),
            "values": list(vals)}


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--cases", type=int, default=6000)
    ap.add_argument("--ticks", type=int, default=2000)
    ap.add_argument("--big-fleet", type=int, default=48)
    a = ap.parse_args(argv)

    rows: Dict[str, List[Dict[str, Any]]] = {"R1_channel": [],
                                             "R2_substrate": [],
                                             "R3_fleet_scale": [],
                                             "R4_policy_drift": []}
    for s in range(a.seeds):
        common.seed_everything(s)
        print(f"  seed {s} ...", flush=True)
        r1 = rung_channel(a.cases, s)
        rows["R1_channel"].append(r1)
        r2 = _nav_rung("R2_substrate", "wall_clearance",
                       {"mode": "discrete", "n_agents": 8, "ticks": a.ticks,
                        "seed": s},
                       {"mode": "continuous", "n_agents": 8, "ticks": a.ticks,
                        "seed": s + 1000}, s)
        rows["R2_substrate"].append(r2)
        r3 = _nav_rung("R3_fleet_scale", "agent_spacing",
                       {"mode": "discrete", "n_agents": 8, "ticks": a.ticks,
                        "seed": s},
                       {"mode": "discrete", "n_agents": a.big_fleet,
                        "ticks": a.ticks, "seed": s + 1000}, s)
        rows["R3_fleet_scale"].append(r3)
        r4 = rung_policy_drift(ticks_before=a.ticks, ticks_after=a.ticks * 2,
                               seed=s)
        rows["R4_policy_drift"].append(r4)
        print(f"    R1 pass={r1['transfer_validity'].get('passed')} "
              f"R2 pass={r2['transfer_validity'].get('passed')} "
              f"R3 pass={r3['transfer_validity'].get('passed')} "
              f"R4 gov_uncovered={r4['summary']['governed_uncovered_end']:.3f} "
              f"ctl={r4['summary']['control_uncovered_end']:.3f}", flush=True)

    out: Dict[str, Any] = {"config": vars(a), "rungs": {}}
    for key in ("R1_channel", "R2_substrate", "R3_fleet_scale"):
        rs = rows[key]
        out["rungs"][key] = {
            "n_seeds": len(rs),
            "passed_count": int(sum(bool(r["transfer_validity"].get("passed"))
                                    for r in rs)),
            "auc": _agg([r["transfer_validity"].get("auc") for r in rs]),
            "catch": _agg([r["transfer_validity"].get("catch") for r in rs]),
            "leak": _agg([r["transfer_validity"].get("leak") for r in rs]),
            "m_transfer": _agg([r["burden"].get("m_transfer") for r in rs]),
            "m_scratch": _agg([r["burden"].get("m_scratch") for r in rs]),
            "burden_ratio": _agg([r["burden"].get("burden_ratio")
                                  for r in rs]),
            "loci": [r["locus"]["locus"] for r in rs],
        }
    rs = rows["R4_policy_drift"]
    out["rungs"]["R4_policy_drift"] = {
        "n_seeds": len(rs),
        "governed_uncovered_end": _agg(
            [r["summary"]["governed_uncovered_end"] for r in rs]),
        "control_uncovered_end": _agg(
            [r["summary"]["control_uncovered_end"] for r in rs]),
        "paired_difference": _agg(
            [r["summary"]["governed_uncovered_end"]
             - r["summary"]["control_uncovered_end"] for r in rs]),
    }

    print("\n  aggregate over seeds")
    for key, v in out["rungs"].items():
        if key == "R4_policy_drift":
            g, c = v["governed_uncovered_end"], v["control_uncovered_end"]
            d = v["paired_difference"]
            print(f"    R4 governed {g['mean']:.3f}+-{g['sd']:.3f}  "
                  f"control {c['mean']:.3f}+-{c['sd']:.3f}  "
                  f"paired diff {d['mean']:+.3f}+-{d['sd']:.3f} "
                  f"(range {d['min']:+.3f}..{d['max']:+.3f})")
            continue
        print(f"    {key:16s} passed {v['passed_count']}/{v['n_seeds']}  "
              f"leak {v['leak']['mean']:.3f}+-{v['leak']['sd']:.3f}  "
              f"m_reuse {v['m_transfer']['values']}  "
              f"m_scratch {v['m_scratch']['values']}  loci={set(v['loci'])}")

    common.save_json("e6_seeds", out)
    print(f"  -> {common.DATA / 'e6_seeds.json'}")
    return out


if __name__ == "__main__":
    main()
