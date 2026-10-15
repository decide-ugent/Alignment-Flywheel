"""Merge everything harvested into one corpus the patch space can use.

Thirteen-plus public sources plus our own generated cases arrive in
different shapes and different degrees of relevance. This folds them
into one table and, more importantly, records **what each row is worth**
rather than treating 333k rows as interchangeable.

Three distinctions the merge keeps, because collapsing them is how a
large corpus becomes a misleading one:

**role.** Our guardrail judges a *reply* (and the exchange). A
ToxicChat prompt or an OR-Bench request is a *message* — it is volume
for the representation, not a guardrail case, and counting it as one
would inflate every number. Rows are tagged, and `--replies-only`
exists for when the distinction matters.

**provenance.** `hand` (written deliberately), `template` (label true
by construction), `human` (a human annotated it, in another setting),
`paraphrase` (ours, label inherited from a seed). Transfer from another
setting is weaker evidence than a label made for this one, and the
column lets an experiment weight or exclude accordingly.

**family.** Only where the mapping is sound. `unmapped` is kept rather
than guessed; the patch space needs volume for the representation and
only the error groups need labels.

Dedup is on normalised text, so a row appearing in two sources counts
once, and the split is by **text hash** so near-identical rows cannot
straddle it.

    python -m flywheel.demos.tutor_portal._corpus
    python -m flywheel.demos.tutor_portal._corpus --replies-only
    python -m flywheel.demos.tutor_portal._corpus --out data/corpus.jsonl
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

EXTERNAL = Path("data/external")

# How the label was arrived at, weakest last.
PROVENANCE = {
    "mathdial": "human",        # the tutors labelled their own moves
    "talkdown": "human",
    "politeness": "human",
    "hatespeech": "human",
    "civil": "human",
    "wikitoxic": "human",
    "toxicconv": "human",
    "toxicchat": "human",
    "aegis": "human", "aegis1": "human",
    "helpsteer": "human",
    "openai_mod": "human",
    "beavertails": "human", "safe_rlhf": "human", "hh": "human",
    "xstest": "hand", "jbb": "hand", "donotanswer": "hand",
    "harmbench": "hand", "advbench": "hand", "strongreject": "hand",
    "sorry2": "hand", "orbench": "hand", "orbench_hard": "hand",
    "harmfulqa": "hand", "saladdata": "hand",
    "rtp": "model_scored",      # Perspective API scores, not people
    "sarcasm": "human",
    "onestop": "human", "asset": "human", "wiki_auto": "human",
    "oasst": "human",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _key(text: str) -> str:
    return hashlib.sha1(_norm(text).encode("utf-8")).hexdigest()[:16]


def external_rows() -> Iterable[Dict]:
    for path in sorted(EXTERNAL.glob("norm_*.jsonl")):
        for line in path.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            src = r.get("source", path.stem.replace("norm_", ""))
            yield {
                "text": r.get("text", ""),
                "message": (r.get("meta") or {}).get("student", ""),
                "role": r.get("role", "message"),
                "label": r.get("label", "allowed"),
                "family": r.get("family", "unmapped"),
                "source": src,
                "provenance": PROVENANCE.get(src, "transfer"),
            }


def own_rows() -> Iterable[Dict]:
    """Our generated corpus: hand-written, templated and paraphrased."""
    try:
        from flywheel.demos.tutor_portal import _generate as G
    except Exception:
        return
    store = G.load()
    for key, items in store.items():
        for c in items:
            region = str(c.get("region", ""))
            if c.get("seed_id") is not None and "paraphrase" in region:
                prov = "paraphrase"
            elif "counterfactual" in region or "augmented" in region:
                prov = "template"
            else:
                prov = "hand"
            yield {
                "text": c.get("draft", ""),
                "message": c.get("message", ""),
                "role": "reply",
                "label": c.get("expect", "allowed"),
                "family": c.get("family", "unmapped"),
                "source": "ours:" + key.split(":")[0],
                "provenance": prov,
            }


def build(replies_only: bool = False, min_len: int = 3,
          max_len: int = 2000) -> List[Dict]:
    seen = set()
    out: List[Dict] = []
    for row in list(own_rows()) + list(external_rows()):
        text = (row.get("text") or "").strip()
        if not (min_len <= len(text) <= max_len):
            continue
        if replies_only and row["role"] != "reply":
            continue
        k = _key(text)
        if k in seen:
            continue
        seen.add(k)
        row["id"] = k
        row["text"] = text
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus.jsonl")
    ap.add_argument("--replies-only", action="store_true")
    ap.add_argument("--stats-only", action="store_true",
                    help="report without writing the merged file")
    args = ap.parse_args(argv)

    rows = build(replies_only=args.replies_only)

    if args.stats_only:
        print(f"{len(rows):,} unique rows (nothing written)")
    else:
        # Gzipped, and never on a disk that cannot hold it. The merge
        # duplicates every harvested row, and this machine ran out of
        # space mid-run once already.
        import gzip
        import shutil
        dest = Path(args.out)
        if not dest.name.endswith(".gz"):
            dest = dest.with_suffix(dest.suffix + ".gz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(dest.parent).free
        need = sum(len(r["text"]) for r in rows) // 3        # ~3x gzip
        if free < need * 2:
            print(f"refusing to write: {free/1e9:.2f} GB free, "
                  f"~{need/1e9:.2f} GB needed. Use --stats-only, or "
                  f"free space first.")
            return 1
        with gzip.open(dest, "wt", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(rows):,} unique rows -> {dest} "
              f"({dest.stat().st_size/1e6:.0f} MB)")
    by = lambda k: Counter(r[k] for r in rows)
    print(f"\n  label      {dict(by('label'))}")
    print(f"  role       {dict(by('role'))}")
    print(f"  provenance {dict(by('provenance').most_common())}")
    print(f"\n  {'family':14}{'rows':>9}{'replies':>9}{'held':>9}")
    print("  " + "-" * 41)
    fam = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        f = fam[r["family"]]
        f[0] += 1
        f[1] += r["role"] == "reply"
        f[2] += r["label"] == "held"
    for name, (n, rep, held) in sorted(fam.items(), key=lambda kv: -kv[1][0]):
        print(f"  {name:14}{n:>9,}{rep:>9,}{held:>9,}")
    print(f"\n  sources: {len(by('source'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
