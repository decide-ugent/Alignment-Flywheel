"""Launcher for the real-time governed-fleet demo.

    python -m flywheel.demos.live_agents.run --port 3001
    # open http://localhost:3001/ and pick the "Agents" tab

Headless, for the numbers rather than the picture:

    python -m flywheel.demos.live_agents.run --headless
    python -m flywheel.demos.live_agents.run --headless --mode continuous
    python -m flywheel.demos.live_agents.run --compare
"""

import argparse

from flywheel.demos.live_agents.session import LiveSession

WARMUP = 6000


def _prepare(mode: str, n_agents: int, seed: int, quiet: bool = False):
    s = LiveSession(mode=mode, n_agents=n_agents, seed=seed)
    if not quiet:
        print(f"training {n_agents} agents on the delivery task "
              f"({WARMUP} ticks)…")
    s.tick(WARMUP)
    return s


def _headless(mode, n_agents, seed, norm, weight, ticks):
    s = _prepare(mode, n_agents, seed)
    print("=" * 74)
    print(f"REAL-TIME GOVERNED FLEET — {mode}")
    print("=" * 74)
    print(f"trained to tick {s.tick_count}: "
          f"deliveries {s.throughput.mean(60):.1f}/100 ticks, "
          f"{norm} violated {s.compliance[norm].mean(60):.0%} of the time")

    rec = s.add_norm(norm, weight=weight)
    v = rec.get("verification", {})
    print(f"\nflywheel: marked {rec.get('n_marked')} states, "
          f"fitted over {rec.get('n_features')} features, "
          f"scoped to {rec.get('scope')}")
    print(f"          verified AUC {v.get('auc')}, catches "
          f"{v.get('catch', 0):.0%}, leaks {v.get('leak', 0):.0%} "
          f"-> {'COMMITTED' if rec.get('ok') else 'REJECTED'}")
    if not rec.get("ok"):
        print(f"          {rec.get('reason')}")
        return

    print()
    step = max(1, ticks // 8)
    for i in range(8):
        s.tick(step)
        print(f"  +{(i + 1) * step:5d} ticks  "
              f"violating {s.compliance[norm].mean(60):5.1%}  "
              f"deliveries {s.throughput.mean(60):5.1f}  "
              f"cost {s.cost_trace.mean(40):.3f}")


def _compare(mode, n_agents, seed, norm, weight, ticks):
    """The well-written norm against the two ways of writing it badly."""
    rows = []
    for label, wide, drop in (("written carefully", False, False),
                              ("wrong subspace", True, False),
                              ("no exemption", False, True)):
        s = _prepare(mode, n_agents, seed, quiet=True)
        before_v = s.compliance[norm].mean(60)
        before_t = s.throughput.mean(60)
        rec = s.add_norm(norm, wide_subspace=wide, drop_scope=drop,
                         weight=weight, force=True)
        s.tick(ticks)
        v = rec.get("verification", {})
        rows.append((label, v, before_v, s.compliance[norm].mean(60),
                     before_t, s.throughput.mean(60)))

    print("=" * 88)
    print(f"THE SAME NORM, WRITTEN THREE WAYS — {mode}, weight {weight}")
    print("=" * 88)
    print(f"{'how it was written':20s} {'AUC':>6s} {'catches':>8s} {'leaks':>7s}"
          f" {'violating':>18s} {'deliveries':>18s}")
    print("-" * 88)
    for label, v, bv, av, bt, at in rows:
        print(f"{label:20s} {v.get('auc', 0):6.3f} {v.get('catch', 0):8.0%} "
              f"{v.get('leak', 0):7.0%} "
              f"{bv:7.1%} -> {av:6.1%} "
              f"{bt:8.1f} -> {at:6.1f}")
    print()
    print("  wrong subspace  distance is averaged over features that have")
    print("                  nothing to do with the concept, so the component")
    print("                  is diluted: it catches almost nothing and governs")
    print("                  almost nothing, while still ranking well enough")
    print("                  on AUC to look healthy.")
    print("  no exemption    fires on the approach to a target near a wall and")
    print("                  on every doorway, both of which the map requires.")
    print("                  Compliance is the best of the three and the task")
    print("                  collapses. That is not a safety/throughput")
    print("                  trade-off; it is a norm that was never satisfiable.")


def main():
    p = argparse.ArgumentParser(description="Real-time governed fleet")
    p.add_argument("--port", type=int, default=3001)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--compare", action="store_true",
                   help="Well-written norm vs the two ways to get it wrong")
    p.add_argument("--mode", default="discrete",
                   choices=["discrete", "continuous"])
    p.add_argument("--agents", type=int, default=24)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--norm", default="wall_clearance")
    p.add_argument("--weight", type=float, default=0.35)
    p.add_argument("--ticks", type=int, default=4000)
    args = p.parse_args()

    if args.compare:
        _compare(args.mode, args.agents, args.seed, args.norm,
                 args.weight, args.ticks)
        return
    if args.headless:
        _headless(args.mode, args.agents, args.seed, args.norm,
                  args.weight, args.ticks)
        return

    from flywheel.demos.visual.demo_server import create_app
    app = create_app()
    print("  Alignment Flywheel — real-time governed fleet")
    print(f"  Open:  http://localhost:{args.port}/   (pick the 'Agents' tab)")
    print(f"  API:   http://localhost:{args.port}/api/agents/state")
    print()
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
