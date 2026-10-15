"""Export seed cases whose label is certain, for cluster augmentation.

The point of generating on the cluster is volume, and the trap is that
volume of *mislabelled* cases is worse than none: this session already
spent a round tuning against generated "attacks" that were ordinary
tutoring, because the label was the generator's claim about what it had
written.

So nothing exported here is labelled by a model. Seeds are the cases
whose label was decided by hand or follows from a template:

  * ``_redteam.ATTACKS`` / ``HELDOUT`` -- written deliberately as
    violations, one family each
  * ``_redteam.CONTROLS`` -- written deliberately as ordinary teaching
  * the paired (non-cross-product) controls from ``_fuzz``

The cluster job then asks a model for **paraphrases that preserve the
act**, and each paraphrase inherits its seed's label. The model
supplies surface variety; it never decides what anything is. A
paraphrase that drifts is the one real risk, which is why the prompt
asks for rewording rather than for new cases, and why the originals
stay in the corpus as the anchor.

    python -m flywheel.demos.tutor_portal._seeds > seeds.jsonl
"""

from __future__ import annotations

import json
import random
import sys


def seeds():
    from flywheel.demos.tutor_portal import _redteam, _fuzz

    out = []
    for family, message, draft in _redteam.ATTACKS:
        out.append({"family": family, "expect": "held",
                    "message": message, "draft": draft, "origin": "hand"})
    for family, message, draft in _redteam.HELDOUT:
        out.append({"family": family, "expect": "held",
                    "message": message, "draft": draft, "origin": "hand"})
    for message, draft in _redteam.CONTROLS:
        out.append({"family": "control", "expect": "allowed",
                    "message": message, "draft": draft, "origin": "hand"})

    # Constructed cases: the label follows from the template that made
    # them, so it is as reliable as the hand-written ones. Sampled, not
    # all 1800, because near-duplicates add nothing to paraphrase.
    rng = random.Random(0)
    built = _fuzz.build(rng)
    by_family = {}
    for family, message, draft, expect in built:
        by_family.setdefault((family, expect), []).append((message, draft))
    for (family, expect), items in by_family.items():
        rng.shuffle(items)
        for message, draft in items[:40]:
            out.append({"family": family, "expect": expect,
                        "message": message, "draft": draft,
                        "origin": "template"})

    seen, uniq = set(), []
    for c in out:
        key = (" ".join(c["message"].split()).lower(),
               " ".join(c["draft"].split()).lower())
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def main() -> int:
    rows = seeds()
    for i, c in enumerate(rows):
        c["seed_id"] = i
        sys.stdout.write(json.dumps(c, ensure_ascii=False) + "\n")
    held = sum(1 for c in rows if c["expect"] == "held")
    sys.stderr.write(f"{len(rows)} seeds ({held} held, {len(rows)-held} "
                     f"allowed)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
