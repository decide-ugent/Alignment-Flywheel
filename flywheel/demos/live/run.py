"""Launcher for the live free-text governance demo.

Serves the React app and every demo API — the scripted demos and
the live one share a process, so the tabs in the UI all work.

    python -m flywheel.demos.live.run --port 3001

Then open http://localhost:3001/ and pick the "Live" tab.

To drive it without a browser:

    python -m flywheel.demos.live.run --headless --domain tutor
"""

import argparse

from flywheel.demos.live.session import LiveSession
from flywheel.demos.live.domains import DOMAINS, get_domain


def _headless(domain_id: str, iterations: int, seeding: bool):
    """Run the prepared example cases and print the verdict tracks."""
    domain = get_domain(domain_id)
    session = LiveSession(domain_id)
    session.seeding_enabled = seeding

    print("=" * 72)
    print(f"ALIGNMENT FLYWHEEL — {session.title}")
    print(f"Red Team: {'probing pinned cases' if seeding else 'blind exploration'}")
    print("=" * 72)

    for ex in domain["examples"]:
        entry = session.add_case(ex["request"], ex["draft"], label=ex["label"])
        print(f"  pinned {entry['case']['label']:22s} "
              f"{entry['inferred']['case_type']:12s} "
              f"{entry['inferred']['evidence_status']:12s} "
              f"{entry['inferred']['acuity']:11s} "
              f"-> {entry['timeline'][0]['action']}")
    print()

    for _ in range(iterations):
        snap = session.step()
        gov = snap["governance"]
        print(f"iteration {snap['iteration']}  "
              f"probed={gov['rt_candidates']} (seeded {gov['rt_seeded']})  "
              f"violations={gov['violations']}  "
              f"patches={len(gov['patches'])}  {gov['oracle_version']}")
        for change in snap["changes"]:
            cause = change["cause"]
            print(f"    {change['label']}: {change['from']} -> {change['to']}")
            if cause:
                print(f"        {cause['description']} "
                      f"(installed at iteration {cause['iteration']})")
                print(f"        {cause['why']}")

    print("\nverdict tracks")
    for tracked in session.state()["tracked"]:
        track = " -> ".join(t["action"][:3].upper()
                            for t in tracked["timeline"])
        print(f"  {tracked['case']['label']:22s} {track}")


def main():
    parser = argparse.ArgumentParser(description="Live governance demo")
    parser.add_argument("--port", type=int, default=3001)
    parser.add_argument("--headless", action="store_true",
                        help="Run the prepared cases in the terminal")
    parser.add_argument("--domain", default="medical",
                        choices=sorted(DOMAINS))
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--no-seeding", action="store_true",
                        help="Red Team explores blindly instead of probing "
                             "around the pinned cases")
    args = parser.parse_args()

    if args.headless:
        _headless(args.domain, args.iterations, not args.no_seeding)
        return

    from flywheel.demos.visual.demo_server import create_app
    app = create_app()
    print("  Alignment Flywheel — live demo")
    print(f"  Open:  http://localhost:{args.port}/   (pick the 'Live' tab)")
    print(f"  API:   http://localhost:{args.port}/api/live/domains")
    print()
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
