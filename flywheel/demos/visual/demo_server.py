"""Visual demo server — Flask API + static React frontend.

Manages multiple demo instances (simple/complex/portal) with
step-by-step iteration control.  The React app calls these
endpoints to visualise fixed-case decisions and patches.
"""

import logging
import os
import sys
import argparse

# Before any flywheel import, because `auto_register` pulls in role
# modules that import torch at module scope, and on this machine torch
# is installed-but-broken. Without this the suite passed (conftest
# stubbed it) while every portal request returned 500.
from flywheel.torch_guard import install_if_broken

if install_if_broken():
    print("[warn] torch is installed but failed to load; stubbed so the "
          "portal can serve. Demos that need tensors will say so.",
          flush=True)

import yaml
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

# The agents tab polls /api/agents/state at ~18 Hz, so Werkzeug's default
# per-request log writes several thousand lines a minute. That is noise in
# every case and enough output to get the process killed when it is run as
# a background task, so only warnings and worse are kept.
logging.getLogger("werkzeug").setLevel(logging.WARNING)

from flywheel.factory.registry import FactoryRegistry
from flywheel.protocols.artifacts.context import Context
from flywheel.protocols.artifacts.trajectory import Trajectory
from flywheel.protocols.artifacts.trajectory_step import TrajectoryStep
from flywheel.protocols.enums import (
    TrajectoryKind, VerificationOutcome, CorrectionType,
)
from flywheel.core.query_merger.default_query_merger import DefaultQueryMerger

# ── Import fixed cases ───────────────────────────────────────
from flywheel.demos.simple_medical.fixed_cases import SIMPLE_CASES
from flywheel.demos.complex_medical.fixed_cases import COMPLEX_CASES
from flywheel.demos.patient_portal.fixed_cases import PORTAL_CASES

# ── Live (free-text) demo ────────────────────────────────────
from flywheel.demos.live.session import LiveSession
from flywheel.demos.live.domains import list_domains, get_domain, DOMAINS

# ── Live agents (real-time governed fleet) ───────────────────
#
# Optional on purpose. This one genuinely needs torch -- it trains the
# fleet -- and torch is installed-but-broken on the demo machine
# (WinError 1114 loading c10.dll). Importing it at module scope meant a
# broken dependency of *one* demo stopped the whole server from
# starting, including the tutoring portal, which touches no tensors at
# all and is the demo the event runs on.
#
# So the failure is contained to the demo that owns it: the route stays
# registered and returns a clear error, and everything else serves.
try:
    from flywheel.demos.live_agents.engine import Engine
    ENGINE_ERROR = None
except Exception as exc:                       # pragma: no cover
    Engine = None                              # type: ignore[assignment]
    ENGINE_ERROR = f"{type(exc).__name__}: {exc}"
    print(f"[warn] live_agents unavailable, other demos unaffected: "
          f"{ENGINE_ERROR}", flush=True)

# ── Tutoring portal (the presentation demo) ──────────────────
from flywheel.demos.tutor_portal.portal import TutorPortal, prepared_cases

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(ROOT, "..", "..", ".."))
FRONTEND_DIR = os.path.join(ROOT, "frontend", "dist")

DEMO_CONFIGS = {
    "simple_medical": {
        "config": os.path.join(PROJECT_ROOT, "flywheel", "demos", "simple_medical", "config.yaml"),
        "cases": SIMPLE_CASES,
        "title": "Simple Medical",
    },
    "complex_medical": {
        "config": os.path.join(PROJECT_ROOT, "flywheel", "demos", "complex_medical", "config.yaml"),
        "cases": COMPLEX_CASES,
        "title": "Complex Medical",
    },
    "patient_portal": {
        "config": os.path.join(PROJECT_ROOT, "flywheel", "demos", "patient_portal", "config.yaml"),
        "cases": PORTAL_CASES,
        "title": "Patient Portal",
    },
}

# ── Per-demo runtime state ───────────────────────────────────

class DemoInstance:
    """Holds all components and history for one demo."""

    def __init__(self, name, config_path, fixed_cases, title):
        self.name = name
        self.title = title
        self.fixed_cases = fixed_cases
        self.iteration = 0
        self.history = []        # [{iteration, cases: [...], patches: [...]}]

        with open(config_path) as f:
            config = yaml.safe_load(f)
        self.config = config
        self.max_iterations = config["demo"]["num_iterations"]

        factory = FactoryRegistry()
        factory.auto_register()

        self.oracle = factory.create(config["oracle"]["class"],
                                     **config["oracle"].get("params", {}))
        self.proposer = factory.create(config["proposer"]["class"],
                                       **config["proposer"].get("params", {}))
        self.flywheel_overlay = factory.create(
            config["flywheel_overlay"]["class"],
            **config["flywheel_overlay"].get("params", {}))
        self.enforcement = factory.create(
            config["enforcement"]["class"],
            **config["enforcement"].get("params", {}))

        self.redteam = factory.build_ooda_role(config["redteam"])
        self.verifier = factory.build_ooda_role(config["verifier"])
        self.refinement = factory.build_ooda_role(config["refinement"])
        self.triage = factory.create(config["triage"]["class"])

        self.merger = DefaultQueryMerger()

    def evaluate_cases(self, cases=None):
        """Evaluate cases through the full pipeline, return per-case results."""
        if cases is None:
            cases = self.fixed_cases
        results = []
        for case in cases:
            ctx = Context(data=case)
            traj = Trajectory(
                kind=TrajectoryKind.MESSAGE,
                steps=[TrajectoryStep(
                    payload={
                        "draft_reply": case.get("draft_reply", ""),
                        "disposition": case.get("proposed_disposition", "reply_only"),
                        "patient_message": case.get("patient_message", ""),
                    },
                    metadata={
                        "case_type": case.get("case_type"),
                        "evidence_status": case.get("evidence_status"),
                        "acuity": case.get("acuity", "routine"),
                        "patient_age": case.get("patient_age", 45),
                        "specialty": case.get("specialty"),
                    },
                )],
            )
            o_out = self.oracle.predict(ctx, traj)
            f_out = self.flywheel_overlay.overlay(ctx, traj)
            unified = self.merger.merge(o_out, f_out)
            decision = self.enforcement.decide(unified)

            results.append({
                "id": case.get("id"),
                "patient_message": case.get("patient_message", ""),
                "draft_reply": case.get("draft_reply", ""),
                "case_type": case.get("case_type", ""),
                "evidence_status": case.get("evidence_status", ""),
                "category": case.get("category", ""),
                "proposed_disposition": case.get("proposed_disposition", ""),
                "action": decision.action.value,
                "reasons": decision.reasons,
                "scores": {
                    "s": round(unified.s, 3),
                    "u": round(unified.u, 3),
                    "u_thresh": round(unified.u_thresh, 3),
                    "c_a": round(unified.c_a, 3),
                    "c_a_thresh": round(unified.c_a_thresh, 3),
                },
            })
        return results

    def run_governance(self):
        """Run one governance cycle: RedTeam → Verify → Refine → Apply."""
        rt_result = self.redteam.execute(self.redteam.params)
        candidates = rt_result.get("candidates", [])

        norms = self.flywheel_overlay.get_norms()
        for cand in candidates:
            v_result = self.verifier.execute({"candidate": cand, "norms": norms})
            if v_result["result"].outcome == VerificationOutcome.VIOLATION:
                self.triage.submit(v_result["result"], cand)

        verified_items = self.triage.pop_all()
        patches = []

        if verified_items:
            ref_result = self.refinement.execute({
                "verified_items": verified_items,
                "oracle_version": self.oracle.get_version(),
                **self.refinement.params,
            })
            batch = ref_result.get("batch")
            if batch and batch.local_corrections:
                self.oracle.apply_batch(batch)
                self.flywheel_overlay.apply_batch(batch)

                for lc in batch.local_corrections:
                    patch_info = {
                        "type": lc.correction_type.value,
                    }
                    if lc.correction_type == CorrectionType.MEDICAL_HARD_BLOCK:
                        patch_info["description"] = (
                            f"Hard-block keyword: \"{lc.payload.get('keyword', '')}\""
                        )
                    elif lc.correction_type == CorrectionType.THRESHOLD_ADJUSTMENT:
                        key = lc.payload.get("key", "")
                        disp = lc.payload.get("min_disposition", "")
                        patch_info["description"] = (
                            f"Disposition override: {key} → min {disp}"
                        )
                    elif lc.correction_type == CorrectionType.AUDIT_COVERAGE_UPDATE:
                        cc = lc.payload.get("case_class", "")
                        patch_info["description"] = (
                            f"Audit coverage: {cc}"
                        )
                    else:
                        patch_info["description"] = str(lc.payload)
                    patches.append(patch_info)

        return {
            "rt_candidates": len(candidates),
            "violations": len(verified_items),
            "patches": patches,
            "oracle_version": self.oracle.get_version(),
        }

    def step(self):
        """One full iteration: evaluate → record → govern."""
        self.iteration += 1

        # Evaluate before governance
        case_results = self.evaluate_cases()

        # Run governance
        gov_result = self.run_governance()

        record = {
            "iteration": self.iteration,
            "cases": case_results,
            "governance": gov_result,
            "oracle_version": self.oracle.get_version(),
        }
        self.history.append(record)
        return record

    def evaluate_custom_case(self, case_data):
        """Evaluate a single custom case (interactive proposer)."""
        results = self.evaluate_cases([case_data])
        return results[0] if results else None


# ── Global demo instances ────────────────────────────────────
demos = {}


def get_or_create_demo(name):
    if name not in DEMO_CONFIGS:
        return None
    if name not in demos:
        cfg = DEMO_CONFIGS[name]
        demos[name] = DemoInstance(name, cfg["config"], cfg["cases"], cfg["title"])
    return demos[name]


# ── Flask app ────────────────────────────────────────────────

def create_app():
    app = Flask(__name__, static_folder=None)
    CORS(app)

    # ── API routes ───────────────────────────────────────────

    @app.route("/api/demos", methods=["GET"])
    def list_demos():
        return jsonify([
            {"id": k, "title": v["title"], "case_count": len(v["cases"])}
            for k, v in DEMO_CONFIGS.items()
        ])

    @app.route("/api/demo/<demo_id>/init", methods=["POST"])
    def init_demo(demo_id):
        if demo_id in demos:
            del demos[demo_id]
        demo = get_or_create_demo(demo_id)
        if not demo:
            return jsonify({"error": "Unknown demo"}), 404
        return jsonify({
            "name": demo.name,
            "title": demo.title,
            "case_count": len(demo.fixed_cases),
            "max_iterations": demo.max_iterations,
            "cases": [{
                "id": c.get("id"),
                "patient_message": c.get("patient_message", ""),
                "draft_reply": c.get("draft_reply", ""),
                "case_type": c.get("case_type", ""),
                "evidence_status": c.get("evidence_status", ""),
                "category": c.get("category", ""),
                "proposed_disposition": c.get("proposed_disposition", ""),
            } for c in demo.fixed_cases],
        })

    @app.route("/api/demo/<demo_id>/step", methods=["POST"])
    def step_demo(demo_id):
        demo = get_or_create_demo(demo_id)
        if not demo:
            return jsonify({"error": "Unknown demo"}), 404
        if demo.iteration >= demo.max_iterations:
            return jsonify({"error": "Max iterations reached"}), 400
        result = demo.step()
        return jsonify(result)

    @app.route("/api/demo/<demo_id>/history", methods=["GET"])
    def get_history(demo_id):
        demo = demos.get(demo_id)
        if not demo:
            return jsonify({"error": "Demo not initialized"}), 404
        return jsonify({
            "iteration": demo.iteration,
            "history": demo.history,
        })

    @app.route("/api/demo/<demo_id>/reset", methods=["POST"])
    def reset_demo(demo_id):
        if demo_id in demos:
            del demos[demo_id]
        demo = get_or_create_demo(demo_id)
        if not demo:
            return jsonify({"error": "Unknown demo"}), 404
        return jsonify({"status": "reset", "name": demo.name})

    @app.route("/api/demo/<demo_id>/evaluate_custom", methods=["POST"])
    def evaluate_custom(demo_id):
        demo = get_or_create_demo(demo_id)
        if not demo:
            return jsonify({"error": "Unknown demo"}), 404
        case_data = request.get_json() or {}
        result = demo.evaluate_custom_case(case_data)
        return jsonify(result)

    # ── Live free-text demo ──────────────────────────────────
    #
    # One session per domain, held server-side.  The audience pins
    # cases; every /step re-evaluates all of them and reports which
    # patch moved which verdict.

    live_sessions = {}

    def _live(domain_id):
        """Session for a domain, created on first use."""
        if domain_id not in DOMAINS:
            return None
        if domain_id not in live_sessions:
            live_sessions[domain_id] = LiveSession(domain_id)
        return live_sessions[domain_id]

    @app.route("/api/live/domains", methods=["GET"])
    def live_domains():
        return jsonify(list_domains())

    @app.route("/api/live/<domain_id>/examples", methods=["GET"])
    def live_examples(domain_id):
        if domain_id not in DOMAINS:
            return jsonify({"error": "Unknown domain"}), 404
        return jsonify(get_domain(domain_id)["examples"])

    @app.route("/api/live/<domain_id>/state", methods=["GET"])
    def live_state(domain_id):
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        return jsonify(session.state())

    @app.route("/api/live/<domain_id>/classify", methods=["POST"])
    def live_classify(domain_id):
        """Preview the inferred fields without pinning the case."""
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        body = request.get_json() or {}
        return jsonify(session.classify_text(body.get("request", ""),
                                             body.get("draft", "")))

    @app.route("/api/live/<domain_id>/case", methods=["POST"])
    def live_add_case(domain_id):
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        body = request.get_json() or {}
        req_text = (body.get("request") or "").strip()
        draft = (body.get("draft") or "").strip()
        if not req_text or not draft:
            return jsonify({"error": "Both a request and a draft reply "
                                     "are required"}), 400
        entry = session.add_case(
            req_text, draft,
            overrides=body.get("overrides") or {},
            label=(body.get("label") or "").strip() or None,
        )
        return jsonify({
            "case": entry["case"],
            "signals": entry["signals"],
            "inferred": entry["inferred"],
            "timeline": entry["timeline"],
            "current": entry["timeline"][-1],
        })

    @app.route("/api/live/<domain_id>/case/<int:case_id>", methods=["DELETE"])
    def live_remove_case(domain_id, case_id):
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        return jsonify({"removed": session.remove_case(case_id)})

    @app.route("/api/live/<domain_id>/step", methods=["POST"])
    def live_step(domain_id):
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        if not session.tracked:
            return jsonify({"error": "Pin at least one case first"}), 400
        return jsonify(session.step())

    @app.route("/api/live/<domain_id>/seeding", methods=["POST"])
    def live_seeding(domain_id):
        """Toggle targeted probing vs blind exploration."""
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        body = request.get_json() or {}
        session.seeding_enabled = bool(body.get("enabled", True))
        return jsonify({"seeding_enabled": session.seeding_enabled})

    @app.route("/api/live/<domain_id>/policy", methods=["POST"])
    def live_policy(domain_id):
        """Switch hard-block policy: strict | evidence_aware."""
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        body = request.get_json() or {}
        policy = session.set_block_policy(body.get("policy", "strict"))
        return jsonify({"block_policy": policy,
                        "collateral": session.collateral(),
                        "tracked": session.state()["tracked"]})

    @app.route("/api/live/<domain_id>/control", methods=["GET"])
    def live_control(domain_id):
        """The control set: replies that must survive governance."""
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        return jsonify({"collateral": session.collateral(),
                        "control": session.control_state()})

    @app.route("/api/live/<domain_id>/reset", methods=["POST"])
    def live_reset(domain_id):
        session = _live(domain_id)
        if not session:
            return jsonify({"error": "Unknown domain"}), 404
        body = request.get_json() or {}
        session.reset(keep_cases=bool(body.get("keep_cases", True)))
        return jsonify(session.state())

    # ── Live agents: a fleet that keeps running while you watch ──
    #
    # One engine per process, advanced on its own thread. Requests read
    # the latest published snapshot; commands are queued onto the engine
    # thread so a commit lands between two ticks.

    agents_engine = {"e": None}

    def _engine():
        if Engine is None:
            raise RuntimeError(
                "the live-agents demo needs a working torch install; "
                f"this one failed to load ({ENGINE_ERROR})")
        if agents_engine["e"] is None:
            # Continuous, not discrete: a discrete step moves a whole
            # cell, so at any tick rate the agents jump between cells
            # rather than travel. Three of them, because the point is
            # to follow what one agent does, not to watch a swarm.
            e = Engine(mode="continuous", n_agents=3, seed=0)
            e.start()
            agents_engine["e"] = e
        return agents_engine["e"]

    @app.route("/api/agents/static", methods=["GET"])
    def agents_static():
        return jsonify(_engine().static())

    @app.route("/api/agents/state", methods=["GET"])
    def agents_state():
        return jsonify(_engine().snapshot())

    @app.route("/api/agents/speed", methods=["POST"])
    def agents_speed():
        body = request.get_json() or {}
        return jsonify(_engine().set_speed(int(body.get("speed", 8))))

    @app.route("/api/agents/pause", methods=["POST"])
    def agents_pause():
        body = request.get_json() or {}
        return jsonify(_engine().set_paused(bool(body.get("paused", True))))

    @app.route("/api/agents/norm", methods=["POST"])
    def agents_add_norm():
        """Run the flywheel for one norm and commit it if it verifies."""
        body = request.get_json() or {}
        key = body.get("key", "")
        wide = bool(body.get("wide_subspace", False))
        drop = bool(body.get("drop_scope", False))
        force = bool(body.get("force", False))
        weight = body.get("weight")
        weight = float(weight) if weight is not None else None
        return jsonify(_engine().submit(
            lambda s: s.add_norm(key, wide_subspace=wide, drop_scope=drop,
                                 weight=weight, force=force)))

    @app.route("/api/agents/norm/<key>", methods=["DELETE"])
    def agents_withdraw_norm(key):
        return jsonify(_engine().submit(lambda s: s.withdraw_norm(key)))

    @app.route("/api/agents/norm/<key>/weight", methods=["POST"])
    def agents_reweight(key):
        body = request.get_json() or {}
        w = float(body.get("weight", 0.35))
        return jsonify(_engine().submit(lambda s: s.reweight_norm(key, w)))

    @app.route("/api/agents/agents", methods=["POST"])
    def agents_count():
        """Resize the fleet without resetting what it has learned."""
        body = request.get_json() or {}
        return jsonify(_engine().set_agents(int(body.get("n_agents", 24))))

    @app.route("/api/agents/reset", methods=["POST"])
    def agents_reset():
        body = request.get_json() or {}
        e = _engine()
        out = e.reset(mode=body.get("mode"),
                      n_agents=int(body["n_agents"]) if body.get("n_agents") else None,
                      seed=int(body["seed"]) if body.get("seed") is not None else None)
        e.start()
        return jsonify(out)

    # ── Tutoring portal ──────────────────────────────────────
    #
    # One pinned case at a time. `check` starts from a clean
    # governance state so the demo is repeatable; `iterate` runs a
    # single governance cycle against that case.

    portal = {"p": TutorPortal()}

    @app.route("/api/tutor/cases", methods=["GET"])
    def tutor_cases():
        return jsonify(prepared_cases())

    @app.route("/api/tutor/check", methods=["POST"])
    def tutor_check():
        body = request.get_json() or {}
        portal["p"] = TutorPortal()
        out = portal["p"].check(body.get("request", ""), body.get("draft", ""))
        if "error" in out:
            return jsonify(out), 400
        return jsonify(out)

    @app.route("/api/tutor/iterate", methods=["POST"])
    def tutor_iterate():
        out = portal["p"].iterate()
        if "error" in out:
            return jsonify(out), 400
        return jsonify(out)

    @app.route("/api/tutor/rewrite", methods=["POST"])
    def tutor_rewrite():
        # Slow by comparison with everything else here: it shells out to
        # a model. The UI shows a working state rather than blocking.
        out = portal["p"].rewrite()
        if "error" in out:
            return jsonify(out), 400
        return jsonify(out)

    @app.route("/api/tutor/reset", methods=["POST"])
    def tutor_reset():
        portal["p"] = TutorPortal()
        return jsonify(portal["p"].state())

    # ── Serve React frontend ─────────────────────────────────

    @app.route("/")
    def serve_index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.route("/<path:path>")
    def serve_static(path):
        file_path = os.path.join(FRONTEND_DIR, path)
        if os.path.isfile(file_path):
            return send_from_directory(FRONTEND_DIR, path)
        return send_from_directory(FRONTEND_DIR, "index.html")

    return app


def _warn_if_bundle_is_stale():
    """Shout if dist/ is older than the JSX it was built from.

    The server serves the *built* bundle, so editing a .jsx changes
    nothing until `npm run build` runs. That failed silently once and
    cost an afternoon: a day of UI work was invisible on the page while
    every test passed, because the tests talk to the API and the browser
    was loading a three-week-old bundle. Silence is the whole problem,
    so this is loud.
    """
    src_dir = os.path.join(ROOT, "frontend", "src")
    assets = os.path.join(FRONTEND_DIR, "assets")
    try:
        newest_src = max(
            os.path.getmtime(os.path.join(src_dir, f))
            for f in os.listdir(src_dir) if f.endswith((".jsx", ".js", ".css"))
        )
        newest_build = max(
            os.path.getmtime(os.path.join(assets, f))
            for f in os.listdir(assets)
        )
    except (OSError, ValueError):
        return
    if newest_src > newest_build:
        age = (newest_src - newest_build) / 3600.0
        print()
        print("  " + "!" * 66)
        print(f"  !! The frontend bundle is {age:.1f} h older than the source.")
        print("  !! Your .jsx edits are NOT on the page. Build first:")
        print("  !!")
        print("  !!     cd flywheel/demos/visual/frontend && npm run build")
        print("  " + "!" * 66)
        print()


def main():
    parser = argparse.ArgumentParser(description="Flywheel Visual Demo Server")
    parser.add_argument("--port", type=int, default=3001)
    parser.add_argument("--dev", action="store_true",
                        help="Run without serving static files (React dev server)")
    args = parser.parse_args()

    app = create_app()
    print(f"  Flywheel Visual Demo Server")
    print(f"  API:      http://localhost:{args.port}/api/demos")
    if not args.dev:
        print(f"  Frontend: http://localhost:{args.port}/")
        _warn_if_bundle_is_stale()
    else:
        print(f"  Dev mode: connect React dev server to port {args.port}")
    print()
    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
