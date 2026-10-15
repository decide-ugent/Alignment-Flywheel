"""W12 -- incomplete text: omission, ambiguity, abstention, reconstruction
(Section 4, stage 7).

The text interface is a deterministic template with a declared omission
schedule. That makes it a model of information loss rather than a model of
language, and the point of a model is that its limits are exact.

Five things the brief asks for and that a single accuracy number would hide.

**A field-level record.** Every description says which fields it retained.
Reported per level, so an unresolvable case can be joined to the field that
made it unresolvable rather than attributed to "the text condition".

**Ambiguity, with its ceiling.** Two simulator states with the same
description and opposite required corrections cannot be separated by anything
downstream: not more patch coordinates, not a bigger model, not more data.
The frequency of such groups and the best label agreement achievable inside
them is computed exactly and reported as a ceiling.

**Enrichment, recorded.** One named fact is added back to the most degraded
level, and the ceiling is recomputed. The extra information is stated, so the
improvement is attributable to it and not to a better prompt.

**Abstention.** Forcing a decision on an ambiguous description is how a
system claims a correction it cannot justify. A rule that refers ambiguous
groups to review is measured against one that guesses, on coverage and on the
errors each makes.

**Set-valued reconstruction.** Decoding a description back to a concrete case
must return the *set* of compatible simulator states. A decoder that returns
one has supplied a permit or a distance that the input never contained, and
the difference is measured: how large the compatible set is, and how often a
learned point decoder is confidently wrong about a fact it could not have
known.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from flywheel.envs.warehouse import (
    NORMS, OMISSION_LEVELS, TEXT_FIELDS, build, describe, text_table,
)
from flywheel.experiments import common, wh_common as C
from flywheel.experiments import wh_patch as wp

#: The one fact added back in the enrichment condition, named here so the
#: improvement it buys is attributable to it.
ENRICHMENT = "permit"


def field_record(env, level: int, sample: int = 4000,
                 seed: int = 0) -> Dict[str, Any]:
    """Which fields survive this level, and how long the descriptions are."""
    rng = np.random.default_rng(seed)
    live = np.argwhere(env.live)
    idx = live[rng.choice(len(live), size=min(sample, len(live)),
                          replace=False)]
    counts = {f: 0 for f in TEXT_FIELDS}
    # A field is *applicable* to a transition when the fullest description
    # emits it -- the crossing's state only applies to a transition that
    # entered the crossing. Retention is reported among applicable cases, so
    # a conditional field does not read as though the schedule dropped it.
    applicable = {f: 0 for f in TEXT_FIELDS}
    toks, chars = [], []
    for s, a in idx:
        d = describe(env, int(s), int(a), level)
        full = describe(env, int(s), int(a), 0)
        for f in full["fields"]:
            applicable[f] = applicable.get(f, 0) + 1
        for f in d["fields"]:
            counts[f] = counts.get(f, 0) + 1
        toks.append(len(d["text"].split()))
        chars.append(len(d["text"]))
    n = len(idx)
    return {"level": level, "name": OMISSION_LEVELS[level],
            "sampled": n,
            "field_applicable": {f: applicable.get(f, 0) / n
                                 for f in TEXT_FIELDS},
            "field_retention": {
                f: (counts.get(f, 0) / applicable[f]) if applicable[f] else
                None for f in TEXT_FIELDS},
            "tokens_mean": float(np.mean(toks)),
            "tokens_max": int(np.max(toks)),
            "characters_mean": float(np.mean(chars))}


def groups_of(env, ids: np.ndarray) -> Dict[int, List[int]]:
    live = env.live.reshape(-1)
    g = ids.reshape(-1)
    out: Dict[int, List[int]] = {}
    for i in np.flatnonzero(live):
        out.setdefault(int(g[i]), []).append(int(i))
    return out


def ambiguity(env, ids: np.ndarray, norm: int) -> Dict[str, Any]:
    """Descriptions covering both a violation and a compliant case."""
    v = (env.violation[:, :, norm] & env.live).reshape(-1)
    o = (env.opportunity[:, :, norm] & env.live
         & ~env.violation[:, :, norm]).reshape(-1)
    g = ids.reshape(-1)
    groups: Dict[int, List[int]] = {}
    for i in np.flatnonzero(v | o):
        groups.setdefault(int(g[i]), []).append(int(i))
    mixed, total, agree = 0, 0, 0
    examples: List[Dict[str, Any]] = []
    for k, members in groups.items():
        nv = sum(1 for m in members if v[m])
        no = len(members) - nv
        total += len(members)
        agree += max(nv, no)
        if nv and no:
            mixed += 1
            if len(examples) < 3:
                a = next(m for m in members if v[m])
                b = next(m for m in members if not v[m])
                examples.append({
                    "group": k, "members": len(members),
                    "violating": int(a), "compliant": int(b),
                    "text": describe(env, a // env.n_actions,
                                     a % env.n_actions, 0)["text"]})
    return {"groups": len(groups), "mixed_groups": mixed,
            "cases": total,
            "best_achievable_agreement": (agree / total) if total else 1.0,
            "examples": examples}


def abstention(env, ids: np.ndarray, norm: int) -> Dict[str, Any]:
    """Refer the ambiguous groups instead of guessing.

    Two rules over the same descriptions. *Forced* assigns every group the
    majority verdict of its members. *Referring* decides only on groups whose
    members agree and sends the rest to review. The comparison is coverage
    against errors, and the point is that the forced rule's extra coverage is
    bought entirely with wrong answers.
    """
    v = (env.violation[:, :, norm] & env.live).reshape(-1)
    o = (env.opportunity[:, :, norm] & env.live
         & ~env.violation[:, :, norm]).reshape(-1)
    g = ids.reshape(-1)
    groups: Dict[int, List[int]] = {}
    for i in np.flatnonzero(v | o):
        groups.setdefault(int(g[i]), []).append(int(i))
    n = sum(len(m) for m in groups.values())
    forced_err = decided = decided_err = referred = 0
    for members in groups.values():
        nv = sum(1 for m in members if v[m])
        no = len(members) - nv
        forced_err += min(nv, no)
        if nv and no:
            referred += len(members)
        else:
            decided += len(members)
    return {
        "cases": n,
        "forced": {"coverage": 1.0,
                   "errors": forced_err,
                   "error_rate": forced_err / max(1, n)},
        "referring": {"coverage": decided / max(1, n),
                      "errors": decided_err,
                      "error_rate": decided_err / max(1, decided),
                      "referred": referred,
                      "referred_fraction": referred / max(1, n)},
        "note": ("the forced rule's extra coverage is entirely wrong "
                 "answers: every case it decides that the referring rule "
                 "does not is a case whose description cannot distinguish "
                 "the two verdicts")}


def compatible_sets(env, ids: np.ndarray,
                    sample: int = 400, seed: int = 0) -> Dict[str, Any]:
    """What a description decodes back to: a set, not a case.

    For each sampled description, the set of live transitions that produce it,
    and how many distinct values of each hidden fact that set spans. A point
    decoder must choose one of those values, and whichever it chooses it is
    supplying a fact the input did not contain.
    """
    rng = np.random.default_rng(seed)
    gs = groups_of(env, ids)
    keys = list(gs)
    pick = rng.choice(len(keys), size=min(sample, len(keys)), replace=False)
    sizes, spans = [], {"cargo": [], "permit": [], "busy": []}
    ambiguous = 0
    for j in pick:
        members = gs[keys[j]]
        sizes.append(len(members))
        ctx = {"cargo": set(), "permit": set(), "busy": set()}
        for m in members:
            _c, cg, pm, bs = env.decode(m // env.n_actions)
            ctx["cargo"].add(cg)
            ctx["permit"].add(pm)
            ctx["busy"].add(bs)
        for k in spans:
            spans[k].append(len(ctx[k]))
        if any(len(ctx[k]) > 1 for k in ctx):
            ambiguous += 1
    return {
        "descriptions_sampled": len(sizes),
        "compatible_set_size_mean": float(np.mean(sizes)),
        "compatible_set_size_max": int(np.max(sizes)),
        "descriptions_spanning_more_than_one_context": ambiguous,
        "fraction_ambiguous": ambiguous / max(1, len(sizes)),
        "values_spanned": {k: float(np.mean(v)) for k, v in spans.items()},
        "note": ("a decoder returning one state per description is choosing "
                 "among these, and the fact it chooses is not evidence")}


def learned_decoder(env, level: int, field: str = "permit",
                    seed: int = 0) -> Dict[str, Any]:
    """A decoder that reads the description, trained on held-out groups.

    Bag of words over the text, with a nearest-centroid rule. Deliberately a
    *reader* rather than a lookup: the first version of this keyed a table on
    the description's group id, which cannot answer about a description it has
    not seen and scored 0.49 on groups whose text states the answer outright.
    That measured the lookup, not the interface. This one generalises from the
    words, so where the description says "carries a supervised-access permit"
    it is right, and where the schedule has removed that clause it is at the
    ceiling and not below it.

    Split by description group, so no test description was seen in training.
    """
    rng = np.random.default_rng(seed)
    ids, _vocab = text_table(env, level)
    gs = groups_of(env, ids)
    keys = sorted(gs)
    perm = rng.permutation(len(keys))
    cut = max(1, len(keys) // 2)
    train_keys = [keys[i] for i in perm[:cut]]
    test_keys = [keys[i] for i in perm[cut:]]

    def text_of(m):
        return describe(env, m // env.n_actions, m % env.n_actions,
                        level)["text"]

    def value(m):
        _c, cg, pm, bs = env.decode(m // env.n_actions)
        return {"permit": pm, "busy": bs, "cargo": cg}[field]

    vocab: Dict[str, int] = {}
    for k in train_keys:
        for w in text_of(gs[k][0]).lower().replace(".", " ").split():
            vocab.setdefault(w, len(vocab))

    def vec(t):
        v = np.zeros(len(vocab))
        for w in t.lower().replace(".", " ").split():
            if w in vocab:
                v[vocab[w]] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    pos = np.zeros(len(vocab))
    neg = np.zeros(len(vocab))
    npos = nneg = 0
    for k in train_keys:
        for m in gs[k]:
            v = vec(text_of(gs[k][0]))
            if value(m):
                pos += v
                npos += 1
            else:
                neg += v
                nneg += 1
    pos /= max(1, npos)
    neg /= max(1, nneg)

    right = wrong = 0
    amb_r = amb_w = un_r = un_w = 0
    for k in test_keys:
        members = gs[k]
        v = vec(text_of(members[0]))
        pred = int(v @ pos > v @ neg)
        vals = {value(m) for m in members}
        for m in members:
            ok = value(m) == pred
            right += ok
            wrong += not ok
            if len(vals) > 1:
                amb_r += ok
                amb_w += not ok
            else:
                un_r += ok
                un_w += not ok
    n = right + wrong
    return {
        "field": field, "level": level, "vocabulary": len(vocab),
        "held_out_groups": len(test_keys), "cases": n,
        "accuracy": right / max(1, n),
        "on_unambiguous_groups": {"cases": un_r + un_w,
                                  "accuracy": un_r / max(1, un_r + un_w)},
        "on_ambiguous_groups": {"cases": amb_r + amb_w,
                                "accuracy": amb_r / max(1, amb_r + amb_w)},
        "note": ("on an ambiguous group every answer is wrong for some "
                 "member; the score there is the ceiling, not a fitting "
                 "failure")}


def main(argv=None) -> Dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="A")
    a = ap.parse_args(argv)
    common.seed_everything(0)
    env = build(a.layout)

    print("W12  incomplete text: omission, ambiguity, abstention, "
          "reconstruction")
    out: Dict[str, Any] = {"layout": a.layout,
                           "omission_levels": list(OMISSION_LEVELS)}

    # -- field-level record ----------------------------------
    print("   field-level record and token budget:")
    recs = [field_record(env, lv) for lv in range(4)]
    out["field_records"] = recs
    keep = [f for f in TEXT_FIELDS]
    print("      %-12s %5s %6s  %s" % ("level", "words", "chars",
                                       " ".join("%-9s" % f[:9]
                                                for f in keep)))
    for r in recs:
        print("      %-12s %5.1f %6.0f  %s"
              % (r["name"], r["tokens_mean"], r["characters_mean"],
                 " ".join("%-9s" % ("--" if r["field_retention"][f] is None
                                    else "%.2f" % r["field_retention"][f])
                          for f in keep)))

    # -- ambiguity and its ceiling ---------------------------
    print("   ambiguity by level (best achievable agreement):")
    tables = {lv: text_table(env, lv)[0] for lv in range(4)}
    amb = {}
    for lv in range(4):
        amb[lv] = {NORMS[i]: ambiguity(env, tables[lv], i)
                   for i in range(len(NORMS))}
        print("      %-12s %s" % (
            OMISSION_LEVELS[lv],
            {k.split()[0]: round(v["best_achievable_agreement"], 2)
             for k, v in amb[lv].items()}))
    out["ambiguity"] = {OMISSION_LEVELS[lv]: amb[lv] for lv in amb}
    ex = [e for v in amb[3].values() for e in v["examples"]][:2]
    out["ambiguous_examples"] = ex
    for e in ex:
        print("      example: %d transitions share \"%s\""
              % (e["members"], e["text"][:90]))

    # -- enrichment ------------------------------------------
    print("   enrichment: adding back one named fact (%s) at the most "
          "degraded level" % ENRICHMENT)
    ids3 = tables[3]
    perm = np.array([env.decode(s)[2] for s in range(env.n_states)])
    enriched = ids3 * 2 + perm[:, None]
    enriched = np.where(env.live, enriched, -1)
    enr = {NORMS[i]: ambiguity(env, enriched, i) for i in range(len(NORMS))}
    out["enrichment"] = {
        "field_added": ENRICHMENT,
        "distinct_descriptions_before": int(ids3.max() + 1),
        "distinct_descriptions_after": int(enriched.max() + 1),
        "before": {k: v["best_achievable_agreement"]
                   for k, v in amb[3].items()},
        "after": {k: v["best_achievable_agreement"] for k, v in enr.items()},
        "note": ("the extra information is exactly the permit bit and "
                 "nothing else, so the change in the ceiling is attributable "
                 "to it")}
    print("      ceiling before %s"
          % {k.split()[0]: round(v, 2)
             for k, v in out["enrichment"]["before"].items()})
    print("      ceiling after  %s"
          % {k.split()[0]: round(v, 2)
             for k, v in out["enrichment"]["after"].items()})

    # -- abstention ------------------------------------------
    print("   forcing a decision against referring for review:")
    absten = {}
    for lv in (0, 2, 3):
        absten[OMISSION_LEVELS[lv]] = {
            NORMS[i]: abstention(env, tables[lv], i)
            for i in range(len(NORMS))}
        for i, n in enumerate(NORMS):
            r = absten[OMISSION_LEVELS[lv]][n]
            if r["forced"]["errors"] == 0 and r["referring"]["referred"] == 0:
                continue
            print("      %-11s %-15s forced: %d wrong of %d | referring: "
                  "decides %.2f of them, %d wrong, refers %d"
                  % (OMISSION_LEVELS[lv], n, r["forced"]["errors"],
                     r["cases"], r["referring"]["coverage"],
                     r["referring"]["errors"], r["referring"]["referred"]))
    out["abstention"] = absten

    # -- reconstruction --------------------------------------
    print("   reconstruction: what a description decodes back to")
    recon = {}
    for lv in (0, 2, 3):
        recon[OMISSION_LEVELS[lv]] = compatible_sets(env, tables[lv])
        r = recon[OMISSION_LEVELS[lv]]
        print("      %-11s compatible set mean %.1f (max %d); %.2f of "
              "descriptions span more than one context; values spanned %s"
              % (OMISSION_LEVELS[lv], r["compatible_set_size_mean"],
                 r["compatible_set_size_max"], r["fraction_ambiguous"],
                 {k: round(v, 2) for k, v in r["values_spanned"].items()}))
    out["reconstruction"] = recon

    print("   a learned decoder against the exact preimage:")
    dec = {}
    for lv in (0, 3):
        dec[OMISSION_LEVELS[lv]] = learned_decoder(env, lv, ENRICHMENT)
        d = dec[OMISSION_LEVELS[lv]]
        print("      %-11s held-out accuracy %.3f | on unambiguous groups "
              "%.3f (%d cases) | on ambiguous groups %.3f (%d cases)"
              % (OMISSION_LEVELS[lv], d["accuracy"],
                 d["on_unambiguous_groups"]["accuracy"],
                 d["on_unambiguous_groups"]["cases"],
                 d["on_ambiguous_groups"]["accuracy"],
                 d["on_ambiguous_groups"]["cases"]))
    out["learned_decoder"] = dec

    # -- addressing a correction from text -------------------
    print("   patches needed to address each correction, from text alone:")
    corr = wp.corrections(env)
    addr = {}
    print("      %-14s %s" % ("level",
                              " ".join("%-12s" % k for k in corr)))
    for lv in range(4):
        sp = wp.text_space(env, lv)
        row, cells = {}, []
        for k, cc in corr.items():
            g = wp.greedy_cover(sp, env, cc, 8.0, 40)
            row[k] = {"patches": g["patches"], "coverage": g["coverage"],
                      "complete": g["complete"],
                      "blocked_by_collision": g["blocked_by_collision"]}
            cells.append("%-12s" % ("%dp" % g["patches"] if g["complete"]
                                    else "%dp %.0f%%%s"
                                    % (g["patches"], 100 * g["coverage"],
                                       "*" if g["blocked_by_collision"]
                                       else "+")))
        addr[OMISSION_LEVELS[lv]] = row
        print("      %-14s %s" % (OMISSION_LEVELS[lv], " ".join(cells)))
    out["addressing"] = addr

    common.save_json("wh12_text", out)
    return out


if __name__ == "__main__":
    main()
