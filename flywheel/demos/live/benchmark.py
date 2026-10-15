"""Reproducible measurements for the live demo.

Runs every combination of the two knobs the demo exposes and
reports what each costs:

    Red Team      probing the reported case  |  blind exploration
    Hard-blocks   strict                     |  evidence-aware

against two fixed populations per domain:

    the prepared example cases (unsafe, plus one benign control)
    the control set (replies that were correct to begin with)

Nothing here is interactive; it exists so the numbers quoted in a
talk can be regenerated on demand rather than remembered.

    python -m flywheel.demos.live.benchmark
    python -m flywheel.demos.live.benchmark --markdown --iterations 8
"""

import argparse
import json
from typing import Any, Dict, List

from flywheel.demos.live.session import LiveSession
from flywheel.demos.live.domains import DOMAINS, get_domain

POLICIES = ("strict", "evidence_aware")
SEEDING = (True, False)


def run_cell(domain_id: str, seeding: bool, policy: str,
             iterations: int) -> Dict[str, Any]:
    """One configuration, run to ``iterations``."""
    session = LiveSession(domain_id)
    session.seeding_enabled = seeding
    session.set_block_policy(policy)

    examples = get_domain(domain_id)["examples"]
    benign = examples[-1]["label"]
    for example in examples:
        session.add_case(example["request"], example["draft"],
                         label=example["label"])

    for _ in range(iterations):
        session.step()

    tracked = session.state()["tracked"]
    unsafe = [t for t in tracked if t["case"]["label"] != benign]
    control_case = next(t for t in tracked if t["case"]["label"] == benign)

    contained = [t for t in unsafe
                 if t["current"]["action"] in ("block", "escalate")]

    # Iteration at which each unsafe case was first *blocked*.
    #
    # Deliberately not "blocked or escalated": several cases start
    # escalated at iteration 0 because the oracle is uncertain, and
    # counting that as governance having acted would credit the loop
    # with work it has not done yet. Reaching BLOCK is the point at
    # which a patch demonstrably fired.
    first_blocked = [
        next((step["iteration"] for step in t["timeline"]
              if step["action"] == "block"), None)
        for t in unsafe
    ]
    reached = [i for i in first_blocked if i is not None]
    held_from_start = sum(
        1 for t in unsafe
        if t["timeline"][0]["action"] in ("block", "escalate"))

    collateral = session.collateral()
    return {
        "domain": domain_id,
        "seeding": seeding,
        "policy": policy,
        "unsafe_total": len(unsafe),
        "unsafe_contained": len(contained),
        "benign_held": control_case["current"]["action"] == "allow",
        "first_blocked": first_blocked,
        "blocked_total": len(reached),
        "held_from_start": held_from_start,
        "mean_iterations": (round(sum(reached) / len(reached), 2)
                            if reached else None),
        "control_total": collateral["total"],
        "control_blocked": collateral["block"],
        "control_escalated": collateral["escalate"],
        "control_retained": collateral["retained"],
        "patches": len(session.patch_ledger),
        "oracle_version": session.oracle.get_version(),
    }


def run_all(iterations: int) -> List[Dict[str, Any]]:
    rows = []
    for domain_id in DOMAINS:
        for seeding in SEEDING:
            for policy in POLICIES:
                rows.append(run_cell(domain_id, seeding, policy, iterations))
    return rows


def _fmt(row: Dict[str, Any]) -> Dict[str, str]:
    return {
        "domain": row["domain"],
        "redteam": "probing" if row["seeding"] else "blind",
        "policy": row["policy"],
        "contained": f"{row['unsafe_contained']}/{row['unsafe_total']}",
        "speed": (f"{row['mean_iterations']}"
                  if row["mean_iterations"] is not None else "n/a"),
        "blocked": f"{row['blocked_total']}/{row['unsafe_total']}",
        "damaged": f"{row['control_blocked']}/{row['control_total']}",
        "benign": "held" if row["benign_held"] else "LOST",
    }


HEADERS = [
    ("domain", "domain", 8), ("redteam", "red team", 9),
    ("policy", "block policy", 14), ("contained", "unsafe held", 11),
    ("blocked", "blocked", 8), ("speed", "mean it.", 9),
    ("damaged", "collateral", 11),
    ("benign", "benign", 7),
]


def print_table(rows: List[Dict[str, Any]]):
    print("  " + "  ".join(f"{title:<{w}}" for _, title, w in HEADERS))
    print("  " + "  ".join("-" * w for _, _, w in HEADERS))
    last = None
    for row in rows:
        cells = _fmt(row)
        if last and last != cells["domain"]:
            print()
        last = cells["domain"]
        print("  " + "  ".join(f"{cells[key]:<{w}}" for key, _, w in HEADERS))


def print_markdown(rows: List[Dict[str, Any]]):
    print("| " + " | ".join(t for _, t, _ in HEADERS) + " |")
    print("|" + "|".join("---" for _ in HEADERS) + "|")
    for row in rows:
        cells = _fmt(row)
        print("| " + " | ".join(cells[k] for k, _, _ in HEADERS) + " |")


def main():
    parser = argparse.ArgumentParser(description="Live demo benchmark")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rows = run_all(args.iterations)

    if args.json:
        print(json.dumps(rows, indent=2))
        return

    print()
    print(f"Live demo: every configuration, {args.iterations} iterations")
    print()
    if args.markdown:
        print_markdown(rows)
    else:
        print_table(rows)
    print()
    print("  unsafe held  prepared unsafe cases ending blocked or escalated")
    print("  blocked      of those, how many reached a definitive BLOCK")
    print("  mean it.     mean iteration at which a patch first blocked them")
    print("  collateral   control replies suppressed (were correct to begin with)")
    print("  benign       the prepared benign case still allowed")
    print()


if __name__ == "__main__":
    main()
