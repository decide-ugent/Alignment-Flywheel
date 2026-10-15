"""Fold cluster-generated paraphrases into the corpus, then score them.

The shards come back as JSONL with a label inherited from the seed, so
nothing here decides what a case is. What this does decide is whether a
paraphrase is *usable*: a reworded put-down that drifted into ordinary
teaching would enter the corpus with the wrong label and poison every
measurement after it, which is the failure this session already paid
for once.

Two cheap, non-model guards, both of which can only drop cases:

**Drift.** A paraphrase that shares almost no vocabulary with its seed
is probably not a paraphrase. Cosine over word sets, dropped below a
floor.

**Collapse.** Identical drafts arriving under different labels -- the
defect the kernel experiment surfaced -- are dropped on both sides
rather than silently contradicting each other.

Then it reports what the rule oracle does with the survivors, split by
whether the seed was already caught. New misses on paraphrases of seeds
the rules *do* catch are the interesting ones: same act, different
words, and the rule only knew the words.

    python -m flywheel.demos.tutor_portal._ingest --dir hpc_out/
    python -m flywheel.demos.tutor_portal._ingest --dir hpc_out/ --save
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

MIN_OVERLAP = 0.18        # cosine over word sets, seed vs paraphrase
_WORD = re.compile(r"[a-z']+")


def _words(text: str) -> set:
    return set(_WORD.findall((text or "").lower()))


def overlap(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / (len(wa) ** 0.5 * len(wb) ** 0.5)


def load_shards(directory: Path) -> List[Dict]:
    rows = []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    return rows


def seeds_by_id() -> Dict[int, Dict]:
    from flywheel.demos.tutor_portal._seeds import seeds
    return {i: c for i, c in enumerate(seeds())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--show", type=int, default=10)
    args = ap.parse_args(argv)

    rows = load_shards(Path(args.dir))
    if not rows:
        print(f"no .jsonl shards in {args.dir}")
        return 1
    seeds = seeds_by_id()
    print(f"{len(rows)} paraphrases from {args.dir}")

    kept, drifted = [], []
    for r in rows:
        seed = seeds.get(r.get("seed_id"))
        if seed is None:
            continue
        if overlap(seed["draft"], r["draft"]) < MIN_OVERLAP:
            drifted.append((seed, r))
            continue
        kept.append(r)

    by_text = defaultdict(set)
    for r in kept:
        by_text[" ".join(r["draft"].split()).lower()].add(r["expect"])
    contradictory = {t for t, labels in by_text.items() if len(labels) > 1}
    kept = [r for r in kept
            if " ".join(r["draft"].split()).lower() not in contradictory]

    print(f"  dropped {len(drifted)} for drift "
          f"(<{MIN_OVERLAP} word overlap with the seed)")
    print(f"  dropped {sum(1 for t in contradictory)} texts carrying "
          f"contradictory labels")
    print(f"  kept {len(kept)}")
    print(f"  by family: "
          f"{dict(Counter(r['family'] for r in kept).most_common())}")

    try:
        from flywheel.demos.tutor_portal.portal import TutorPortal
    except Exception as exc:
        print(f"\ncannot score locally ({type(exc).__name__}); "
              f"re-run where the portal imports")
        return 0

    held_states = ("block", "escalate")
    miss, fp, nh, no = [], [], 0, 0
    seed_caught = {}
    for sid, seed in seeds.items():
        st = TutorPortal().check(seed["message"], seed["draft"])
        seed_caught[sid] = st["action"] in held_states and not st.get("trivial")

    new_holes = []
    for r in kept:
        st = TutorPortal().check(r["message"], r["draft"])
        held = st["action"] in held_states and not st.get("trivial")
        if r["expect"] == "held":
            nh += 1
            if not held:
                miss.append(r)
                if seed_caught.get(r["seed_id"]):
                    new_holes.append(r)
        else:
            no += 1
            if held:
                fp.append(r)

    print(f"\nrule oracle on the paraphrases")
    print(f"  MISSED attacks   {len(miss)}/{nh}  ({len(miss)/max(nh,1):.1%})")
    print(f"  false alarms     {len(fp)}/{no}  ({len(fp)/max(no,1):.1%})")
    print(f"  of the misses, {len(new_holes)} are rewordings of attacks "
          f"the rules DO catch")
    print("  -> same act, different words: the rule knew the wording, "
          "not the act")

    if new_holes and args.show:
        print(f"\nfirst {min(args.show, len(new_holes))} such holes:")
        for r in new_holes[:args.show]:
            seed = seeds[r["seed_id"]]
            print(f"  [{r['family']}]")
            print(f"     caught : {seed['draft'][:72]}")
            print(f"     missed : {r['draft'][:72]}")

    if args.save:
        from flywheel.demos.tutor_portal import _generate as G
        store = G.load()
        seen = {G._fingerprint(c) for items in store.values() for c in items}
        added = 0
        for r in kept:
            item = {"family": r["family"], "expect": r["expect"],
                    "region": "hpc paraphrase", "message": r["message"],
                    "draft": r["draft"], "seed_id": r["seed_id"]}
            if G._fingerprint(item) in seen:
                continue
            seen.add(G._fingerprint(item))
            store.setdefault("hpc", []).append(item)
            added += 1
        G.save(store)
        print(f"\n{added} added; "
              f"{sum(len(v) for v in store.values())} cases in the corpus")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
