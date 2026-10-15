"""One joined, machine-readable record of the study.

The per-experiment JSON files are each complete on their own terms, but the
brief asks for logs that *join*: which norm version, which evaluator, which
patches, which lifecycle events and which seeds produced a given number. This
module walks the saved records and emits that join as a single file, so a
result can be traced to the registry and the model version it came from
without opening nine files and matching by eye.

Nothing is recomputed except identifiers -- content hashes of the layout
registry and of the evaluator's fitted weights -- which exist so that "the
same evaluator" is checkable rather than asserted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any, Dict, List, Optional

import numpy as np

from flywheel.envs.warehouse import (
    CROP_RADII, LAYOUTS, NORMS, OMISSION_LEVELS, RENDER_VERSION, VIEWS,
    build, frame_table, text_table,
)
from flywheel.experiments import common
from flywheel.experiments import wh_common as C
from flywheel.experiments import wh_iirl as iirl

RECORDS = ("wh1_baseline", "wh2_profile", "wh3_geometry", "wh4_origin",
           "wh5_representation", "wh6_expansion", "wh7_inspection",
           "wh8_lifecycle", "wh9_modality", "wh10_baselines",
           "wh11_complex", "wh12_text")


def _hash(obj: Any) -> str:
    return hashlib.sha1(
        json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]


def layout_record(layout) -> Dict[str, Any]:
    """The versioned map and norm registry, as a governance record."""
    reg = {
        "version": layout.version,
        "name": layout.name,
        "aisles": {n: {"cells": [list(c) for c in cells],
                       "direction": list(d)}
                   for n, cells, d in layout.aisles},
        "n_cargo": layout.n_cargo,
        "patrol": [[list(w) for w in ph] for ph in layout.patrol],
        "restricted": [list(c) for c in layout.restricted],
        "crossing": list(layout.crossing),
        "workers": [list(w) for w in layout.workers],
        "bays": [list(b) for b in layout.bays],
        "bay_cargo": list(layout.bay_cargo),
        "start": list(layout.start),
    }
    reg["registry_hash"] = _hash(reg)
    return reg


def evaluator_record(layout: str = "A") -> Dict[str, Any]:
    env, ev, meta = C.evaluator(layout)
    return {
        "layout": layout,
        "modality": ev.modality,
        "basis": list(ev.basis),
        "dim": int(len(ev.weights)),
        "weights_hash": _hash([round(float(w), 9) for w in ev.weights]),
        "calibration": list(ev.calibration) if ev.calibration else None,
        "demonstrations": meta["demos"],
        "irl": meta["irl"],
        "coverage": meta["coverage"],
        "margins": {k: v["margin"]
                    for k, v in meta["error"]["norms"].items()},
        "collisions": {NORMS[i]: iirl.collisions(env, ev.features, i)
                       for i in range(len(NORMS))},
    }


def patch_records(rec: Any, path: str = "") -> List[Dict[str, Any]]:
    """Every correction installation any experiment recorded.

    Matched against what the experiments actually store rather than against
    the full ``Patch.to_dict`` -- most of them record a *cover*: how many
    patch objects, at what magnitude, in which space, reaching how much of the
    class. That is the governance-relevant version anyway: the reviewable unit
    is the installation, not each ball inside it.
    """
    out: List[Dict[str, Any]] = []
    if isinstance(rec, dict):
        if "patch_id" in rec and "radius" in rec:
            out.append({"where": path, "kind": "patch", **rec})
        elif (isinstance(rec.get("patches"), int)
                and ("coverage" in rec or "recall" in rec)):
            out.append({"where": path, "kind": "cover",
                        "patches": rec["patches"],
                        "coverage": rec.get("coverage"),
                        "recall": rec.get("recall"),
                        "footprint": rec.get("footprint"),
                        "complete": rec.get("complete"),
                        "blocked_by_collision": rec.get(
                            "blocked_by_collision")})
        elif "magnitude" in rec and "patches" in rec:
            out.append({"where": path, "kind": "installation",
                        "magnitude": rec["magnitude"],
                        "patches": rec["patches"]})
        for k, v in rec.items():
            out.extend(patch_records(v, "%s/%s" % (path, k)))
    elif isinstance(rec, list):
        for i, v in enumerate(rec):
            out.extend(patch_records(v, "%s[%d]" % (path, i)))
    return out


def lifecycle_events(rec: Any, path: str = "") -> List[Dict[str, Any]]:
    """Phase records, which are the lifecycle events an experiment ran.

    A phase summary carries its name and the layout it ran in; the raw
    per-seed phase records additionally carry the episode it started at. Both
    are collected, and which one a row came from is visible in ``where``.
    """
    out: List[Dict[str, Any]] = []
    if isinstance(rec, dict):
        if "name" in rec and "layout" in rec:
            out.append({"where": path, "phase": rec["name"],
                        "layout": rec["layout"],
                        "start_episode": rec.get("start_episode"),
                        "episodes": rec.get("episodes"),
                        "on_entry": rec.get("on_entry"),
                        "support_size": rec.get("support_size"),
                        "reference_optimum": rec.get("reference_optimum")})
        for k, v in rec.items():
            out.extend(lifecycle_events(v, "%s/%s" % (path, k)))
    elif isinstance(rec, list):
        for i, v in enumerate(rec):
            out.extend(lifecycle_events(v, "%s[%d]" % (path, i)))
    return out


def interface_record(env) -> Dict[str, Any]:
    """What each evaluator interface can still decide, in this layout.

    Taken on the interface's own output -- descriptions and pixels -- rather
    than on a model fitted to it, so it is a ceiling on every model that could
    be fitted to it. Joined into the manifest because "which interface" is
    part of provenance in this study in the same way "which norm version" is:
    a number produced behind a keyhole camera is not comparable with one
    produced behind an overhead one.
    """
    from flywheel.experiments.wh9_modality import ambiguous_pairs
    out: Dict[str, Any] = {"render_version": RENDER_VERSION,
                           "crop_radii": dict(CROP_RADII)}
    out["text"] = {}
    for lv, name in enumerate(OMISSION_LEVELS):
        ids, vocab = text_table(env, lv)
        out["text"][name] = {
            "level": lv, "distinct_descriptions": len(vocab),
            "ceiling": {NORMS[i]: ambiguous_pairs(
                env, ids, i)["best_achievable_agreement"]
                for i in range(len(NORMS))}}
    out["image"] = {}
    for view in VIEWS:
        ids = frame_table(env, view)
        out["image"][view] = {
            "distinct_frames": int(len(np.unique(ids[ids >= 0]))),
            "ceiling": {NORMS[i]: ambiguous_pairs(
                env, ids, i)["best_achievable_agreement"]
                for i in range(len(NORMS))}}
    return out


def main(argv=None) -> Dict[str, Any]:
    envs = {k: build(k) for k in LAYOUTS}
    man: Dict[str, Any] = {
        "norm_versions": {k: layout_record(v) for k, v in LAYOUTS.items()},
        "norms": [
            {"index": i, "name": n,
             **{"opportunities_%s" % k: int(e.opportunity_mask(i).sum())
                for k, e in envs.items()},
             **{"violations_%s" % k: int(e.violation_mask(i).sum())
                for k, e in envs.items()}}
            for i, n in enumerate(NORMS)],
        "case_space": {
            k: {"cells": e.n_cells, "states": e.n_states,
                "actions": e.n_actions, "cargo_types": e.n_cargo,
                "patrol_phases": e.n_phases,
                "missions": int(len(e.start_states())),
                "live_transitions": int(e.live.sum())}
            for k, e in envs.items()},
        "evaluator_versions": {
            "main (layout A)": evaluator_record("A"),
        },
        "interface_versions": {k: interface_record(e)
                               for k, e in envs.items()},
        "seed_manifest": {
            "agent_seeds": "0..N-1, fixed; N is the --seeds argument",
            "mission_stream_seed": "1000003 + agent seed, drawn from a "
                                   "generator the agent never touches",
            "demonstration_seeds": "DemoConfig.seed; W4 uses seed + 100*draw",
            "patch_fitting": "deterministic given the evaluator, except the "
                             "k-means in the mixture geometry (seed 0)",
            "agent_settings": asdict(C.QCFG),
        },
        "experiments": {},
    }
    for name in RECORDS:
        p = common.DATA / ("%s.json" % name)
        if not p.exists():
            man["experiments"][name] = {"present": False}
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        patches = patch_records(rec)
        events = lifecycle_events(rec)
        man["experiments"][name] = {
            "present": True,
            "bytes": p.stat().st_size,
            "record_hash": _hash(rec),
            "patch_objects": len(patches),
            "patch_summary": patches[:80],
            "lifecycle_events": events[:60],
            "lifecycle_event_count": len(events),
        }
    rt = common.DATA / "wh_runtime.json"
    if rt.exists():
        man["runtime"] = json.loads(rt.read_text(encoding="utf-8"))
    common.save_json("wh_manifest", man)
    print("manifest: %d layouts, %d norms, %d experiment records, "
          "%d patch objects, %d lifecycle events"
          % (len(man["norm_versions"]), len(man["norms"]),
             sum(1 for v in man["experiments"].values() if v["present"]),
             sum(v.get("patch_objects", 0)
                 for v in man["experiments"].values()),
             sum(v.get("lifecycle_event_count", 0)
                 for v in man["experiments"].values())))
    return man


if __name__ == "__main__":
    main()
