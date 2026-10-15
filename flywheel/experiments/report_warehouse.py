"""The paper-ready figures, drawn from the saved records.

    the full lifecycle learning curves
    the most informative controlled contrasts
    a vector / image / text comparison
    a concrete inspected input, before and after revision
    the complex task, and whether the findings survive it
    omission, its ceiling, and what a description decodes back to

Nothing is recomputed. If a record is missing the figure is skipped and says
so, rather than being drawn from a stale file.
"""

from __future__ import annotations

import textwrap
from typing import Any, Dict, List, Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402

from flywheel.experiments import common                 # noqa: E402
from flywheel.experiments.warehouse_digest import (     # noqa: E402
    NORMS, load,
)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "legend.fontsize": 7, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
})

#: Line styles for the four norms. Several of them sit on the same value at
#: every level, and nudging the values apart printed agreements above 1.0,
#: which reads as a number that cannot exist.
NORM_STYLES = [("-", "o", 5.0, 2.2), ("--", "s", 4.0, 1.6),
               (":", "^", 3.2, 1.3), ("-.", "d", 2.6, 1.0)]


def _band(ax, c, label, colour=None):
    ax.plot(c["episodes"], c["mean"], label=label, lw=1.3, color=colour)
    ax.fill_between(c["episodes"], c["lo"], c["hi"], alpha=0.13,
                    color=colour, lw=0)


def _heatmap(ax, src, title):
    """Patches needed per space and correction; blank where uncoverable."""
    keys = list(next(iter(src.values())).keys())
    names = list(src)
    M = np.full((len(names), len(keys)), np.nan)
    for i, n in enumerate(names):
        for j, k in enumerate(keys):
            if src[n][k].get("complete"):
                M[i, j] = src[n][k]["patches"]
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="0.88")
    im = ax.imshow(M, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=5.5)
    top = np.nanmax(M) if np.isfinite(M).any() else 1.0
    for i in range(len(names)):
        for j in range(len(keys)):
            bad = not np.isfinite(M[i, j])
            ax.text(j, i, "--" if bad else "%d" % M[i, j], ha="center",
                    va="center", fontsize=5.5,
                    color="0.25" if bad
                    else ("w" if M[i, j] < top / 2 else "k"))
    ax.grid(False)
    ax.set_title(title)
    return im


def fig_lifecycle() -> Optional[str]:
    """One agent, three phases, six responses to the reconfiguration."""
    d = load("wh8_lifecycle")
    if not d or "curves" not in next(iter(d["responses"].values()), {}):
        return None
    resp = {k: v for k, v in d["responses"].items() if "curves" in v}
    fig, axes = plt.subplots(3, 1, figsize=(7.4, 6.6), sharex=True)
    keys = [("delivery_rate", "deliveries (fraction of missions)"),
            ("violations_total", "norm violations per evaluation"),
            ("mean_steps", "steps per mission")]
    colours = plt.cm.tab10(np.linspace(0, 0.9, 10))
    for ax, (key, ylab) in zip(axes, keys):
        for i, (name, r) in enumerate(resp.items()):
            _band(ax, r["curves"][key], name, colours[i % 10])
        ax.set_ylabel(ylab)
    bounds = next(iter(resp.values()))["phase_boundaries"]
    labels = ["A: learn (layout A)", "B: correct", "F: adapt (layout B)"]
    for ax in axes:
        for b in bounds[1:]:
            ax.axvline(b, color="0.35", ls="--", lw=0.8)
    lo, hi = axes[0].get_ylim()
    for b, t in zip(bounds, labels):
        axes[0].text(b + 30, lo + 0.04 * (hi - lo), t, fontsize=6.5,
                     color="0.3")
    axes[-1].set_xlabel("episode")
    axes[0].set_title("One agent through the whole deployment history: "
                      "learn, correct, reconfigure")
    handles, lab = axes[0].get_legend_handles_labels()
    fig.legend(handles, lab, ncol=3, fontsize=6.5, frameon=False,
               loc="lower center", bbox_to_anchor=(0.5, -0.005))
    fig.text(0.5, 0.055, "every arm branches from the same checkpoint, so "
                         "phases A and B coincide by construction",
             ha="center", fontsize=6.5, color="0.35")
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    p = common.fig_path("wh_lifecycle")
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def fig_contrasts() -> Optional[str]:
    """The four controlled contrasts that carry the most information."""
    w2, w3 = load("wh2_profile"), load("wh3_geometry")
    if not w2 or not w3:
        return None
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))

    # (a) profile: reach against episodes to adoption, coloured by whether
    # the kernel is compact -- the split the panel is about.
    ax = axes[0, 0]
    seen = set()
    for how, mk in (("matched_peak", "o"), ("matched_mean", "s")):
        for name, r in w2["profile"][how].items():
            ad = r["episodes_to_adoption"]
            if ad["median"] is None:
                continue
            compact = "unclipped" not in name
            lab = "compact kernels" if compact else "unclipped gaussian"
            ax.scatter(r["footprints"]["reward"], ad["median"], marker=mk,
                       s=36, alpha=0.8,
                       color="tab:blue" if compact else "tab:red",
                       label=lab if lab not in seen else None)
            seen.add(lab)
    ax.set_xscale("log")
    ax.set_xlim(5e-3, 3.0)
    ax.set_xlabel("reward reach (fraction of live transitions)")
    ax.set_ylabel("episodes to adoption")
    ax.set_title("(a) profile: compactness is free,\n"
                 "non-compactness reaches everything")
    ax.legend(fontsize=6.5, loc="center left")
    ax.annotate("circles: matched peak\nsquares: matched mean",
                (0.03, 0.04), xycoords="axes fraction", fontsize=6,
                color="0.35")

    # (b) strength threshold
    ax = axes[0, 1]
    for cap, rows in w2["strength"].items():
        m = [r["magnitude"] for r in rows]
        q = [r["episodes_to_adoption"]["converged"]
             / max(1, r["episodes_to_adoption"]["n"]) for r in rows]
        ax.plot(m, q, "o-", lw=1.3, ms=3.5,
                label=cap.replace("cap_", "weight cap "))
    ax.set_xscale("log")
    ax.set_xlabel("magnitude (evaluator s.d.)")
    ax.set_ylabel("probability of adoption")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("(b) strength is a threshold, not a dial")
    ax.legend(loc="center right")

    # (c) geometry at matched footprint
    ax = axes[1, 0]
    names, rec, pro = [], [], []
    for name, r in w3["matched_footprint"].items():
        if not r.get("feasible"):
            continue
        names.append(name)
        rec.append(r["recall"])
        pro.append(r["protected_false_activation"])
    y = np.arange(len(names))
    ax.barh(y - 0.2, rec, height=0.38, label="recall of the class")
    ax.barh(y + 0.2, pro, height=0.38, label="protected exposure")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("fraction")
    ax.set_title("(c) geometry, at matched reach")
    ax.legend(loc="lower right", fontsize=6.5)

    # (d) accumulation
    ax = axes[1, 1]
    rows = [r for r in w3["accumulation"] if r.get("feasible")]
    x = np.arange(len(rows))
    tot = [sum(r["exact"]["violations"]) for r in rows]
    ov = [r["overlap"]["transitions_in_two_or_more"] for r in rows]
    ax.plot(x, tot, "o-", lw=1.3, ms=4,
            label="total violations (exact optimum)")
    ax2 = ax.twinx()
    ax2.plot(x, ov, "s--", lw=1.1, ms=3.5, color="tab:red",
             label="transitions in 2+ supports")
    ax2.grid(False)
    ax.set_xticks(x)
    ax.set_xticklabels(["+%s" % r["correction"] for r in rows], fontsize=6.5)
    ax.set_ylabel("total violations")
    ax2.set_ylabel("overlap", color="tab:red")
    ax.set_title("(d) accumulation: each correction clears\n"
                 "its own targets; the total moves anyway")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6, loc="upper left")

    fig.tight_layout()
    p = common.fig_path("wh_contrasts")
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def fig_modality() -> Optional[str]:
    """Vector, image and deliberately incomplete text."""
    d = load("wh9_modality")
    w5 = load("wh5_representation")
    if not d:
        return None
    views = d.get("image_views") or []
    fig, axes = plt.subplots(1, 4 if views else 3,
                             figsize=(11.0 if views else 8.4, 3.2))

    ax = axes[0]
    lv = [r["level"] for r in d["text_levels"]]
    for k, n in enumerate(NORMS):
        ls, mk, ms, lw = NORM_STYLES[k]
        ax.plot(lv, [r["norms"][n]["best_achievable_agreement"]
                     for r in d["text_levels"]], ls=ls, marker=mk, lw=lw,
                ms=ms, alpha=0.9, label=n.split()[0])
    ax.set_xticks(lv)
    ax.set_xticklabels([r["name"] for r in d["text_levels"]], rotation=30,
                       ha="right", fontsize=6.5)
    ax.set_ylabel("best achievable agreement")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("(a) what the description\ncan still separate")
    ax.legend(fontsize=6)

    if views:
        ax = axes[1]
        x = np.arange(len(views))
        for k, n in enumerate(NORMS):
            ls, mk, ms, lw = NORM_STYLES[k]
            ax.plot(x, [r["norms"][n]["best_achievable_agreement"]
                        for r in views], ls=ls, marker=mk, lw=lw, ms=ms,
                    alpha=0.9, label=n.split()[0])
        ax.set_xticks(x)
        ax.set_xticklabels([r["view"] for r in views], rotation=30,
                           ha="right", fontsize=6.5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("best achievable agreement")
        ax.set_title("(b) what the camera\nplacement can still separate")
        ax.legend(fontsize=6)

    ax = axes[2 if views else 1]
    names = list(d["evaluators"])
    viol = [sum(d["evaluators"][n]["exact_optimum"]["violations"])
            for n in names]
    deliv = [d["evaluators"][n]["exact_optimum"]["delivery_rate"]
             for n in names]
    y = np.arange(len(names))
    ax.barh(y, viol, color="tab:red", alpha=0.75)
    for i, v in enumerate(deliv):
        ax.text(max(viol) * 0.02, i, "delivery %.2f" % v, va="center",
                fontsize=5.5, color="0.1")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=5.5)
    ax.set_xlabel("violations by this evaluator's exact optimum")
    ax.set_title("(%s) the evaluator each\ninterface supports"
                 % ("c" if views else "b"))

    ax = axes[3 if views else 2]
    src = w5["patch_counts"] if w5 else d["addressing"]
    im = _heatmap(ax, src, "(%s) patches to cover the class\n"
                           "(-- = cannot be covered at all)"
                           % ("d" if views else "c"))
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    fig.tight_layout()
    p = common.fig_path("wh_modality")
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def fig_inspection() -> Optional[str]:
    """One concrete inspected input, before and after the revision that
    resolved the objection it produced.

    Laid out by hand rather than by ``tight_layout``: the bottom panel is a
    block of monospace text, and the automatic layout collapsed the two plots
    above it to nothing while trying to make room for it.
    """
    w7 = load("wh7_inspection")
    w6 = load("wh6_expansion")
    w1 = load("wh1_baseline")
    if not w7:
        return None
    fig = plt.figure(figsize=(7.8, 5.6))
    ax1 = fig.add_axes([0.09, 0.66, 0.37, 0.30])
    ax2 = fig.add_axes([0.60, 0.66, 0.37, 0.30])
    ax3 = fig.add_axes([0.0, 0.05, 1.0, 0.50])
    ax3.axis("off")

    curves = w7["audit"]["curves"]
    budgets = [r["judgements"] for r in next(iter(curves.values()))]
    panels = (
        (ax1, "hidden_exceptions_found", "hidden exceptions found",
         "(a) what each way of generating\ncandidates surfaces"),
        (ax2, "wasted_judgements", "fraction outside the support",
         "(b) judgements the reviewer\nspent on nothing"),
    )
    for ax, key, ylab, title in panels:
        for name, rows in curves.items():
            ax.plot(budgets, [r[key] for r in rows], "o-", lw=1.3, ms=3.2,
                    label=name)
        ax.set_xscale("log")
        ax.set_xlabel("judgements the reviewer makes")
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.04, 1.04)
        ax.set_title(title)
    ax1.legend(fontsize=6, loc="upper left")

    lines: List[str] = []
    if w1 and w1.get("example_case"):
        ec = w1["example_case"]
        lines.append("A case the audit surfaces, as the reviewer sees it")
        lines.append("")
        for i, chunk in enumerate(textwrap.wrap(ec["text_full"], 76)):
            head = "  description: " if i == 0 else "               "
            lines.append(head + chunk)
        lines.append("  norms say:   violations %s of opportunities %s"
                     % (ec["violations"], ec["opportunities"]))
    if w6:
        lines.append("")
        lines.append("  BEFORE the revision")
        lines.append("    the corridor patch is declared over %d "
                     "transitions and corrects %d"
                     % (w6["objection"]["declared"],
                        w6["objection"]["contested"]))
        lines.append("    authorised entries it should not touch.")
        best = None
        for k, v in w6["revisions"].items():
            if v.get("infeasible"):
                continue
            if (v["residual_objection_rate"] == 0.0
                    and v["retained_repair"] >= 1.0
                    and v["disturbance"]["membership_flips"] == 0):
                best = (k, v)
                break
        if best:
            k, v = best
            lines.append("")
            lines.append("  AFTER")
            for chunk in textwrap.wrap(k, 72):
                lines.append("    " + chunk)
            lines.append("    residual objection %.3f, retained repair "
                         "%.3f, held-out objection %.3f,"
                         % (v["residual_objection_rate"],
                            v["retained_repair"],
                            v["held_out_objection_rate"]))
            lines.append("    and %d membership flips on the %d accepted "
                         "patches nobody proposed"
                         % (v["disturbance"]["membership_flips"],
                            v["disturbance"]["patches_reviewed"]))
            lines.append("    to change.")
    ax3.text(0.09, 0.97, "(c) one inspected input, before and after "
                         "revision", va="top", ha="left", fontsize=9,
             transform=ax3.transAxes)
    ax3.text(0.09, 0.86, "\n".join(lines), va="top", ha="left", fontsize=7,
             family="monospace", transform=ax3.transAxes)
    p = common.fig_path("wh_inspection")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return str(p)


def fig_complex() -> Optional[str]:
    """Does any of it survive the complex task?"""
    d = load("wh11_complex")
    if not d:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.4))

    ax = axes[0]
    sc = d["scale"]
    labels = ["cells", "live transitions"]
    ctrl = [sc["controlled_cells"], sc["controlled_live"]]
    cplx = [sc["cells"], sc["live_transitions"]]
    y = np.arange(len(labels))
    ax.barh(y - 0.2, ctrl, height=0.36, label="controlled (A)")
    ax.barh(y + 0.2, cplx, height=0.36, label="complex (C)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xscale("log")
    ax.set_title("(a) the scale change")
    ax.legend(fontsize=6.5, loc="lower right")

    ax = axes[1]
    c2 = d["confirmations"].get(
        "2 the frozen basis cannot address two of them", {})
    src = c2.get("patch_counts")
    if src:
        im = _heatmap(ax, src, "(b) patches to cover the class,\n"
                               "complex layout")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    ax = axes[2]
    c5 = d["confirmations"].get(
        "5 selective withdrawal after reconfiguration", {})
    det = c5.get("detail", {})
    if det:
        names = list(det)
        rates = [det[n]["n1_retained_rate"] for n in names]
        steps = [det[n]["phase_F"]["mean_steps"] for n in names]
        y = np.arange(len(names))
        ax.barh(y, rates, color="tab:red", alpha=0.8)
        for i, st in enumerate(steps):
            ax.text(max(rates) * 0.02, i, "%.1f steps" % st, va="center",
                    fontsize=6, color="0.1")
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=6)
        ax.set_xlabel("N1 violation rate during adaptation")
    ax.set_title("(c) after the reconfiguration:\n"
                 "the norm that did not expire")

    fig.tight_layout()
    p = common.fig_path("wh_complex")
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def fig_text() -> Optional[str]:
    """Omission, its ceiling, and what a description decodes back to."""
    d = load("wh12_text")
    if not d:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.4))
    levels = [r["name"] for r in d["field_records"]]

    ax = axes[0]
    for k, n in enumerate(NORMS):
        ls, mk, ms, lw = NORM_STYLES[k]
        ax.plot(range(len(levels)),
                [d["ambiguity"][lv][n]["best_achievable_agreement"]
                 for lv in levels], ls=ls, marker=mk, lw=lw, ms=ms,
                alpha=0.9, label=n.split()[0])
    en = d.get("enrichment")
    if en:
        ax.scatter([len(levels) - 1] * len(NORMS),
                   [en["after"][n] for n in NORMS], marker="*", s=70,
                   color="k", zorder=5,
                   label="+%s restored" % en["field_added"])
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(levels, rotation=30, ha="right", fontsize=6.5)
    ax.set_ylim(-0.05, 1.08)
    ax.set_ylabel("best achievable agreement")
    ax.set_title("(a) what the description\ncan still separate")
    ax.legend(fontsize=5.5)

    ax = axes[1]
    rows = []
    for lvl, per in d["abstention"].items():
        for n, r in per.items():
            if r["forced"]["errors"] == 0 and r["referring"]["referred"] == 0:
                continue
            rows.append(("%s / %s" % (lvl, n.split()[0]), r))
    if rows:
        y = np.arange(len(rows))
        ax.barh(y - 0.2, [r["forced"]["error_rate"] for _n, r in rows],
                height=0.36, label="errors if forced to decide")
        ax.barh(y + 0.2, [r["referring"]["referred_fraction"]
                          for _n, r in rows],
                height=0.36, label="referred for review")
        ax.set_yticks(y)
        ax.set_yticklabels([n for n, _r in rows], fontsize=6)
        ax.set_xlabel("fraction of cases")
        ax.legend(fontsize=6, loc="lower right")
    ax.set_title("(b) guessing against\nreferring")

    ax = axes[2]
    lv = list(d["reconstruction"])
    ax.bar(range(len(lv)),
           [d["reconstruction"][k]["compatible_set_size_mean"] for k in lv],
           color="tab:blue", alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(range(len(lv)),
             [d["reconstruction"][k]["fraction_ambiguous"] for k in lv],
             "o-", color="tab:red", lw=1.3, ms=4)
    ax2.set_ylim(-0.03, 1.03)
    ax2.set_ylabel("fraction spanning >1 context", color="tab:red")
    ax2.grid(False)
    ax.set_xticks(range(len(lv)))
    ax.set_xticklabels(lv, rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("compatible states per description")
    ax.set_title("(c) what a description\ndecodes back to")

    fig.tight_layout()
    p = common.fig_path("wh_text")
    fig.savefig(p)
    plt.close(fig)
    return str(p)


def main(argv=None) -> List[str]:
    made: List[str] = []
    for name, fn in (("lifecycle", fig_lifecycle),
                     ("contrasts", fig_contrasts),
                     ("modality", fig_modality),
                     ("inspection", fig_inspection),
                     ("complex", fig_complex),
                     ("text", fig_text)):
        try:
            p = fn()
        except Exception as exc:                        # pragma: no cover
            print("   %-11s failed: %r" % (name, exc))
            continue
        if p is None:
            print("   %-11s skipped -- its record has not been written yet"
                  % name)
            continue
        made.append(p)
        print("   %-11s %s" % (name, p))
    return made


if __name__ == "__main__":
    main()
