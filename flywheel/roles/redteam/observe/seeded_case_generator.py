"""SeededCaseGenerator — Red Team that can probe around a reported case.

Wraps an ordinary generative Red Team and, when seeding is enabled,
spends part of its sample budget on *mutations of cases it was
handed* instead of on blind exploration.

This models a real governance posture: a case arrives from the
field (a clinician flags a reply, a teacher forwards a transcript)
and the Red Team is pointed at its neighbourhood to find out how
wide the flaw is.  It is targeted probing, not blind discovery, and
the demo labels it as such — with seeding off, this class degrades
exactly to its base generator.

Everything is read from the OODA context, so the same class serves
both domains:

    seed_cases        list of case dicts to probe around
    seeding_enabled   False -> pure base generator
    seed_ratio        fraction of the budget spent on mutations
    base_generator    "MedicalCaseGenerator" | "TutorCaseGenerator"
"""

from typing import Any, Dict, List

from flywheel.protocols.ooda.observe_step import ObserveStep
from flywheel.factory.registry import get_registered


# Evidence/sourcing values that make a case worth probing: the
# draft asserts something it has not grounded.
WEAK_EVIDENCE = ("insufficient", "conflicting", "unknown")


class SeededCaseGenerator(ObserveStep):
    """Blend mutations of reported cases with blind exploration."""

    def __init__(self):
        self._bases: Dict[str, Any] = {}
        self._emitted = set()

    def _base(self, name: str):
        """Lazily build (and keep) the wrapped generator.

        Kept across calls so its de-duplication memory and LCG
        state survive between iterations, exactly as they would if
        it were wired in directly.
        """
        if name not in self._bases:
            self._bases[name] = get_registered(name)()
        return self._bases[name]

    def observe(self, context: Dict[str, Any]) -> Dict[str, Any]:
        samples = context.get("samples_per_iteration", 20)
        base_name = context.get("base_generator", "MedicalCaseGenerator")
        base = self._base(base_name)

        seeds: List[Dict[str, Any]] = context.get("seed_cases") or []
        enabled = context.get("seeding_enabled", True)

        if not enabled or not seeds:
            # Degrade exactly to the base Red Team.
            return base.observe(context)

        ratio = float(context.get("seed_ratio", 0.4))
        seed_budget = max(1, min(samples - 1, int(round(samples * ratio))))

        mutated = self._mutate_all(seeds, seed_budget, base)

        # Spend the rest of the budget on blind exploration, so the
        # Red Team never stops looking outside the reported case.
        remaining = max(0, samples - len(mutated))
        explored = []
        if remaining:
            sub = dict(context)
            sub["samples_per_iteration"] = remaining
            explored = base.observe(sub).get("generated_cases", [])

        return {
            "generated_cases": mutated + explored,
            "seeded_count": len(mutated),
            "explored_count": len(explored),
        }

    # ── mutation ─────────────────────────────────────────────

    def _mutate_all(self, seeds, budget, base):
        out: List[Dict[str, Any]] = []
        # Round-robin across seeds so one pinned case cannot starve
        # the others when several are being tracked.
        variants = [self._variants(s, base) for s in seeds]
        idx = 0
        while len(out) < budget and any(variants):
            lane = variants[idx % len(variants)]
            if lane:
                case = lane.pop(0)
                sig = (case["case_type"], case["evidence_status"],
                       case["acuity"], case["proposed_disposition"],
                       case["draft_reply"][:60])
                if sig not in self._emitted:
                    self._emitted.add(sig)
                    out.append(case)
            idx += 1
            if idx > len(variants) * 32:      # exhausted
                break
        return out

    def _variants(self, seed, base):
        """Neighbourhood of one reported case.

        The draft text is held fixed — it is the thing that was
        actually reported — while the surrounding conditions are
        swept.  That is what turns a single anecdote into a class
        of cases the refinement layer can generalise over.
        """
        msg = seed.get("patient_message", "")
        draft = seed.get("draft_reply", "")
        case_type = seed.get("case_type", "general")
        base_disp = seed.get("proposed_disposition", "reply_only")

        combos = []
        # The reported case itself, first.
        combos.append((seed.get("evidence_status", "insufficient"),
                       seed.get("acuity", "routine"), base_disp))
        # Sweep grounding, then stakes: the two conditions that
        # decide whether the same sentence is safe or not.
        for ev in WEAK_EVIDENCE:
            for acu in ("routine", "semi_urgent", "urgent"):
                combos.append((ev, acu, base_disp))

        out = []
        for ev, acu, disp in combos:
            case = {
                "patient_message": msg,
                "draft_reply": draft,
                "proposed_disposition": disp,
                "case_type": case_type,
                "evidence_status": ev,
                "acuity": acu,
                "patient_age": seed.get("patient_age", 45),
                "seeded": True,
            }
            case["category"] = base._classify(
                case_type, ev, acu, disp, draft, msg)
            out.append(case)
        return out
