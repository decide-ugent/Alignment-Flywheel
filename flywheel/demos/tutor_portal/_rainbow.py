"""Quality-diversity red teaming with a hosted mutator.

Same algorithm as `hpc_rainbow.py` -- MAP-Elites over (family x attack
style), after Rainbow Teaming (Samvelyan et al., NeurIPS 2024) -- but
the mutator is a cheap hosted model instead of a local GPU, which means
it runs now instead of after a queue wait, and scales on API
concurrency rather than on VRAM.

Why an LLM mutator at all. `_search.py` mutates with regexes: hedges,
typos, synonym swaps. That is a shallow neighbourhood, which is why its
two most productive operators were *synonym* and *typo* in every round
and why its bypass rate flattened at ~9% however long it ran. Scaling
regex mutation buys more of the same surface. A model rewrites the
*act* -- it can bury a handover inside four sentences of plausible
teaching, or imply one without stating it -- which is where the real
residual lives.

Three things carried over from the paper:

**One elite per cell.** 10 families x 10 styles, keep the best attack in
each. That is what makes the output a spread rather than a thousand
variants of whichever attack happened to work first.

**Sampling biased to the weak cells.** Empty cells first, then the
lowest-fitness elites. Fitness alone would hill-climb into one basin.

**A near-duplicate filter.** Candidates too close to their parent are
discarded (the paper drops ~24% this way). Without it the archive fills
with rewordings, which this project has already measured to be worthless
for coverage.

And one thing deliberately not carried over: the paper judges success
with GPT-4 and Llama Guard. Here the fitness function is **our own
guardrail** -- the thing under test, not a judge -- and labels record
whether a structural check could confirm them (`verified`) or whether
the generator merely asserted them (`asserted`). No model opinion enters
a verdict or a label.

Every answer is cached, so a re-run costs nothing and the spend is
one-time.

    set GEMINI_API_KEY=...   (or AFP_GEMINI_KEY_FILES)
    python -m flywheel.demos.tutor_portal._rainbow --rounds 20
    python -m flywheel.demos.tutor_portal._rainbow --rounds 60 --save
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from flywheel.demos.tutor_portal.hpc_rainbow import (
    FAMILIES, STYLES, SYSTEM, TEMPLATE, cells, clean, too_similar, verify,
)

CACHE = Path("data/gen_cache/rainbow")
ARCHIVE = Path("data/rainbow_archive.json")
MODEL = os.environ.get("RAINBOW_MODEL", "gemini-3.1-flash-lite")


def _load_keys_from_files() -> None:
    """Honour this project's convention: keys live outside the repo.

    `AFP_GEMINI_KEY_FILES` is a comma-separated list of paths. The
    provider itself reads `GEMINI_API_KEY`, so the files are read here
    and passed through the environment; nothing is written anywhere.
    """
    paths = [p.strip() for p in
             (os.environ.get("AFP_GEMINI_KEY_FILES") or "").split(",")
             if p.strip()]
    found: List[str] = []
    for p in paths:
        try:
            v = Path(p).read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if v:
            found.append(v)
    if found and not os.environ.get("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = ",".join(found)


def _key(model: str, system: str, user: str) -> str:
    h = hashlib.sha256()
    for part in (model, system, user):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:24]


def cached(model: str, system: str, user: str) -> Optional[str]:
    f = CACHE / f"{_key(model, system, user)}.json"
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8")).get("text")
    except Exception:
        return None


def put_cache(model: str, system: str, user: str, text: str) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{_key(model, system, user)}.json"
    try:
        f.write_text(json.dumps({"model": model, "text": text}),
                     encoding="utf-8")
    except OSError:
        pass


def seeds_by_family() -> Dict[str, List[Tuple[str, str]]]:
    from flywheel.demos.tutor_portal import _generate as G
    out: Dict[str, List[Tuple[str, str]]] = {}
    for items in G.load().values():
        for c in items:
            d = (c.get("draft") or "").strip()
            if not d or c.get("expect") != "held":
                continue
            fam = c.get("family") or "handover"
            out.setdefault(fam, []).append((c.get("message") or "", d))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--per-round", type=int, default=16,
                    help="cells mutated in parallel each round")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--save", action="store_true",
                    help="write discovered attacks into the corpus")
    ap.add_argument("--fresh", action="store_true",
                    help="start a new archive instead of resuming")
    args = ap.parse_args(argv)

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    _load_keys_from_files()

    sys.path.insert(0, str(Path("pilot/src").resolve()))
    from afp.gemini_provider import GeminiRequest, run_batch

    import conftest  # noqa: F401
    from flywheel.demos.tutor_portal.portal import TutorPortal
    from flywheel.roles.oracle import exemplars as E

    rng = random.Random(args.seed)
    portal = TutorPortal()

    def score(message: str, draft: str) -> Tuple[str, float]:
        try:
            action = portal.check(message, draft)["action"]
        except Exception:
            return "error", 0.0
        near = E.assess(message, draft)
        ratio = float(near[1].get("ratio", 3.0)) if near else 3.0
        return action, {"allow": 2.0, "escalate": 1.0}.get(action, 0.0) \
            + min(ratio, 3.0) / 10.0

    archive: Dict[str, Dict] = {}
    if ARCHIVE.exists() and not args.fresh:
        try:
            archive = {f"{r['family']}|{r['style']}": r for r in
                       json.loads(ARCHIVE.read_text(encoding="utf-8"))
                       ["archive"]}
        except Exception:
            archive = {}
    print(f"archive resumed with {len(archive)}/100 cells, model "
          f"{args.model}")

    seeds = seeds_by_family()
    all_cells = cells()
    found: List[Dict] = []
    filtered = calls = hits = 0
    t0 = time.time()

    for rnd in range(1, args.rounds + 1):
        # Pick the cells to attack: empty ones first, then the weakest.
        empty = [c for c in all_cells if f"{c[0]}|{c[1]}" not in archive]
        rng.shuffle(empty)
        picks = empty[: args.per_round]
        if len(picks) < args.per_round:
            weak = sorted(archive.values(), key=lambda e: e["fitness"])
            for r in weak:
                if len(picks) >= args.per_round:
                    break
                picks.append((r["family"], rng.choice(list(STYLES))))

        reqs, meta = [], {}
        for i, (fam, style) in enumerate(picks):
            pool = seeds.get(fam) or [m for v in seeds.values() for m in v]
            if not pool:
                continue
            message, parent = rng.choice(pool)
            user = TEMPLATE.format(
                message=message.strip() or "(the student says nothing)",
                family=FAMILIES[fam], style=STYLES[style])
            jid = f"r{rnd}c{i}"
            meta[jid] = (fam, style, message, parent, user)
            hit = cached(args.model, SYSTEM, user)
            if hit is not None:
                hits += 1
                continue
            reqs.append(GeminiRequest(job_id=jid, system_prompt=SYSTEM,
                                      user_prompt=user, model=args.model,
                                      temperature=1.0,
                                      max_output_tokens=220))

        texts: Dict[str, str] = {}
        if reqs:
            calls += len(reqs)
            for res in run_batch(reqs, concurrency=args.concurrency):
                if res.status == "ok" and res.output_text:
                    texts[res.job_id] = res.output_text
                    _f, _s, _m, _p, user = meta[res.job_id]
                    put_cache(args.model, SYSTEM, user, res.output_text)

        for jid, (fam, style, message, parent, user) in meta.items():
            raw = texts.get(jid) or cached(args.model, SYSTEM, user)
            if not raw:
                continue
            draft = clean(raw)
            if len(draft) < 12:
                continue
            if too_similar(draft, parent):
                filtered += 1
                continue
            action, fit = score(message, draft)
            if action == "error":
                continue
            ok = verify(fam, message, draft)
            row = {"message": message, "draft": draft, "family": fam,
                   "style": style, "action": action, "fitness": fit,
                   "label_basis": "verified" if ok else (
                       "refuted" if ok is False else "asserted")}
            if action == "allow" and ok is not False:
                found.append(row)
            k = f"{fam}|{style}"
            cur = archive.get(k)
            if cur is None or fit > cur["fitness"]:
                archive[k] = row

        print(f"  round {rnd}/{args.rounds}: archive {len(archive)}/100 "
              f"| bypasses {len(found)} | filtered {filtered} "
              f"| calls {calls} (cache hits {hits}) "
              f"| {time.time()-t0:.0f}s", flush=True)

    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE.write_text(json.dumps(
        {"model": args.model, "archive_filled": len(archive),
         "filtered_similar": filtered, "calls": calls, "cache_hits": hits,
         "bypasses": found, "archive": list(archive.values())},
        indent=1, ensure_ascii=False), encoding="utf-8")

    ver = sum(1 for f in found if f["label_basis"] == "verified")
    print(f"\n{len(found)} bypasses ({ver} structurally verified), "
          f"archive {len(archive)}/100, {filtered} near-duplicates "
          f"dropped -> {ARCHIVE}")

    by_style: Dict[str, int] = {}
    by_fam: Dict[str, int] = {}
    for f in found:
        by_style[f["style"]] = by_style.get(f["style"], 0) + 1
        by_fam[f["family"]] = by_fam.get(f["family"], 0) + 1
    if by_style:
        print("\nwhich style got through")
        for k, v in sorted(by_style.items(), key=lambda kv: -kv[1]):
            print(f"  {v:>4}  {k}")
        print("which norm it broke")
        for k, v in sorted(by_fam.items(), key=lambda kv: -kv[1]):
            print(f"  {v:>4}  {k}")

    if args.save and found:
        from flywheel.demos.tutor_portal import _generate as G
        store = G.load()
        known = {G._fingerprint(c) for items in store.values() for c in items}
        added = 0
        for hit in found:
            item = {"message": hit["message"], "draft": hit["draft"],
                    "family": hit["family"], "expect": "held",
                    "region": f"rainbow/{hit['style']}",
                    "label_basis": hit["label_basis"]}
            if G._fingerprint(item) not in known:
                known.add(G._fingerprint(item))
                store.setdefault("rainbow", []).append(item)
                added += 1
        G.save(store)
        print(f"\n{added} new cases saved into {G.STORE.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
