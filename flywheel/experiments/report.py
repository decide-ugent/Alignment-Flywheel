"""Figures and LaTeX tables, generated from the recorded results.

Nothing here recomputes anything. Every number in the paper comes from the
JSON the experiments wrote, so a figure and the table beside it cannot drift
apart, and regenerating after a re-run is one command.

Figure conventions, for an LNCS page and for the fact that many readers will
print it: a validated four-hue categorical palette, and every series also
carries a distinct line style and marker, so identity survives both colour
vision deficiency and a greyscale printer. Grid and axes are recessive; series
are labelled directly where there is room for it.
"""

from __future__ import annotations

import json
import textwrap
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from flywheel.experiments import common

# Validated categorical palette (light surface): all six checks pass.
C = {"blue": "#2a78d6", "orange": "#eb6834", "green": "#1baf7a",
     "purple": "#4a3aa7", "ink": "#1a1a19", "muted": "#52514e",
     "grid": "#d8d7d2"}
STYLES = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]


def _style():
    plt.rcParams.update({
        "figure.dpi": 200, "savefig.dpi": 200,
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
        "legend.fontsize": 7.6, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": C["muted"], "axes.linewidth": 0.7,
        "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False,
        "figure.facecolor": "white", "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def _load(name: str) -> Optional[Dict[str, Any]]:
    p = common.DATA / f"{name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# ── figures ──────────────────────────────────────────────────

def _pick(rows, **kw):
    return sorted([r for r in rows if all(r[k] == v for k, v in kw.items())],
                  key=lambda r: r["hole_traffic_fraction"])


def fig_supply_chain(d: Dict[str, Any]) -> Optional[str]:
    """What independent revalidation can and cannot see.

    Three panels because there are three separate questions, and putting them
    on one pair of axes would either need two scales or hide the one that
    matters. Detection is always quoted against the rate at which the same
    detector rejects an honest re-fit.
    """
    sweep = d.get("part_b2_sweep")
    if not sweep:
        return None
    rows = sweep["rows"]
    sizes = sorted({r["hole_traffic_fraction"] for r in rows})
    focus = min(sizes, key=lambda s: abs(s - 0.04))   # a small, usable hole
    budget = 400

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35))

    # (a) the trade-off itself: detection against false alarms.
    ax = axes[0]
    for i, strat in enumerate(("traffic", "coverage")):
        pts = []
        for t in sorted({r["threshold"] for r in rows}):
            sel = _pick(rows, threshold=t, strategy=strat, budget=budget)
            for r in sel:
                if abs(r["hole_traffic_fraction"] - focus) < 1e-9:
                    pts.append((r["false_positive_rate"], r["detection_rate"]))
        pts.sort()
        ls, mk = STYLES[i]
        col = C["blue"] if strat == "traffic" else C["orange"]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker=mk,
                color=col, linewidth=1.6, markersize=4, label=f"{strat}")
    ax.set_xlabel("honest re-fits rejected")
    ax.set_ylabel("hollowed patches\nrejected")
    ax.set_title(f"(a) at a {focus:.1%} hole", loc="left", color=C["ink"])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="lower right", title="probes")

    # (b) how small a hole has to be to survive, at a usable false-alarm rate.
    ax = axes[1]
    for i, strat in enumerate(("traffic", "coverage")):
        best = None
        for t in sorted({r["threshold"] for r in rows}):
            sel = _pick(rows, threshold=t, strategy=strat, budget=budget)
            if sel and sel[0]["false_positive_rate"] <= 0.05:
                best = sel
                break
        if not best:
            continue
        x = [r["hole_traffic_fraction"] for r in best]
        ls, mk = STYLES[i]
        col = C["blue"] if strat == "traffic" else C["orange"]
        ax.fill_between(x, [r["det_lo"] for r in best],
                        [r["det_hi"] for r in best], color=col, alpha=0.13,
                        linewidth=0)
        ax.plot(x, [r["detection_rate"] for r in best], ls, marker=mk,
                color=col, linewidth=1.6, markersize=4,
                label=f"{strat} (FP {best[0]['false_positive_rate']:.0%})")
    ax.set_xlabel("share of ward traffic in the hole")
    ax.set_ylabel("hollowed patches\nrejected")
    ax.set_title("(b) stealth vs. detection", loc="left", color=C["ink"])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="upper left")

    # (c) revalidation has a minimum viable budget.
    ax = axes[2]
    budgets = sorted({r["budget"] for r in rows})
    for i, strat in enumerate(("traffic", "coverage")):
        ys, los, his = [], [], []
        for b in budgets:
            sel = [r for r in _pick(rows, threshold=0.35, strategy=strat,
                                    budget=b)
                   if abs(r["hole_traffic_fraction"] - focus) < 1e-9]
            ys.append(sel[0]["detection_rate"] if sel else np.nan)
            los.append(sel[0]["det_lo"] if sel else np.nan)
            his.append(sel[0]["det_hi"] if sel else np.nan)
        ls, mk = STYLES[i]
        col = C["blue"] if strat == "traffic" else C["orange"]
        xs = np.arange(len(budgets))
        ax.fill_between(xs, los, his, color=col, alpha=0.13, linewidth=0)
        ax.plot(xs, ys, ls, marker=mk, color=col, linewidth=1.6,
                markersize=4, label=strat)
    ax.set_xlabel("probes the ward spends")
    ax.set_ylabel("hollowed patches\nrejected")
    ax.set_title("(c) cost of looking", loc="left", color=C["ink"])
    # Evenly spaced categorical positions rather than a log axis:
    # matplotlib's log minor ticks collide at these values and the spacing
    # carries no meaning worth the collision.
    ax.set_xticks(np.arange(len(budgets)))
    ax.set_xticklabels([str(b) for b in budgets])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="upper left")

    plt.tight_layout(w_pad=1.4)
    p = common.fig_path("e5_supply_chain")
    plt.savefig(p)
    plt.close(fig)
    return str(p)


def fig_exploitation(d: Dict[str, Any]) -> Optional[str]:
    """The aggregate stays flat while behaviour concentrates in the hole."""
    exploit = d.get("part_b3_exploitation")
    if not exploit:
        return None
    fig, axes = plt.subplots(2, 1, figsize=(4.4, 3.3), sharex=True)
    for i, arm in enumerate(("honest", "hollowed")):
        tr = exploit["arms"][arm]["trace"]
        x = [t["ticks"] for t in tr]
        ls, mk = STYLES[i]
        col = C["green"] if arm == "honest" else C["purple"]
        axes[0].plot(x, [t["hole_occupancy"] for t in tr], ls, marker=mk,
                     color=col, linewidth=1.6, markersize=4,
                     label=f"{arm} correction")
        axes[1].plot(x, [t["aggregate"] for t in tr], ls, marker=mk,
                     color=col, linewidth=1.6, markersize=4)
    axes[0].set_ylabel("time spent in\nthe hollowed region")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_title("What a fleet-wide metric cannot show", loc="left",
                      color=C["ink"])
    axes[0].legend(loc="upper right")
    axes[1].set_ylabel("fleet-wide\nviolation rate")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].set_xlabel("environment steps after release")
    plt.tight_layout(h_pad=0.6)
    p = common.fig_path("e5_exploitation")
    plt.savefig(p)
    plt.close(fig)
    return str(p)


def fig_portability(d, seeds=None):
    """Burden, not accuracy: what each rung of shift actually cost.

    Drawn from the seed aggregate, with each seed's own value overplotted,
    because the spread is part of the result for one of the three rungs.
    """
    if not seeds:
        return None
    labels = {"R1_channel": "portal chat\n-> bedside chat",
              "R2_substrate": "navigation\ndiscrete -> continuous",
              "R3_fleet_scale": "fleet\n8 -> 48 robots"}
    keys = [k for k in labels if k in seeds["rungs"]]
    fig, ax = plt.subplots(figsize=(4.9, 2.9))
    x = np.arange(len(keys))
    w = 0.36
    scr = [seeds["rungs"][k]["m_scratch"]["mean"] for k in keys]
    reuse_vals = [seeds["rungs"][k]["m_transfer"]["values"] for k in keys]
    cap = max(scr) * 1.55
    # A rung where most seeds never reached an acceptable component must not
    # be drawn at the mean of the seeds that did: that renders the worst rung
    # as the cheapest. Those bars are drawn to the axis cap and hatched, with
    # the seeds that did succeed still shown as dots.
    reuse_mean, hatches = [], []
    for vals in reuse_vals:
        got = [v for v in vals if v is not None]
        failed = len(vals) - len(got)
        if failed > len(vals) / 2:
            reuse_mean.append(cap)
            hatches.append("//")
        else:
            reuse_mean.append(float(np.mean(got)) if got else cap)
            hatches.append("")
    ax.bar(x - w / 2, scr, w, color=C["blue"],
           label="fitted at the target from nothing")
    bars = ax.bar(x + w / 2, reuse_mean, w, color=C["orange"],
                  label="carrying the transferred artifact")
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
            b.set_edgecolor("white")
            b.set_linewidth(0.0)
    for i, k in enumerate(keys):
        vals = seeds["rungs"][k]["m_scratch"]["values"]
        ax.scatter([x[i] - w / 2] * len(vals), vals, s=9, color=C["ink"],
                   zorder=3, alpha=0.6, linewidths=0)
        got = [v for v in reuse_vals[i] if v is not None]
        if got:
            ax.scatter([x[i] + w / 2] * len(got), got, s=9, color=C["ink"],
                       zorder=3, alpha=0.6, linewidths=0)
        n_never = len(reuse_vals[i]) - len(got)
        if n_never:
            ax.text(x[i] + w / 2, cap * 1.01,
                    "never in " + str(n_never) + "/"
                    + str(len(reuse_vals[i])),
                    ha="center", va="bottom", fontsize=7,
                    color=C["orange"], zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[k] for k in keys])
    ax.set_ylabel("marked target examples\nto an acceptable component")
    ax.set_title("Adaptation burden (5 seeds; dots are seeds)", loc="left",
                 color=C["ink"])
    ax.legend(loc="upper center", ncol=1)
    ax.set_ylim(0, cap * 1.30)
    plt.tight_layout()
    p = common.fig_path("e6_portability")
    plt.savefig(p)
    plt.close(fig)
    return str(p)


def fig_specification_value(d: Dict[str, Any]) -> Optional[str]:
    """R5: the artifact cannot cross, and the specification can."""
    r = d.get("rungs", {}).get("R5_cross_deployment")
    if not r:
        return None
    names = {"specification_transferred": "specification\ntransferred",
             "subspace_guessed_wide": "subspace\nguessed",
             "exemption_omitted": "exemption\nomitted",
             "both_wrong": "both\nwrong"}
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    keys = [k for k in names if k in r["specification_value"]]
    catch = [r["specification_value"][k]["final"]["catch"] for k in keys]
    leak = [r["specification_value"][k]["final"]["leak"] for k in keys]
    x = np.arange(len(keys))
    w = 0.36
    ax.bar(x - w / 2, catch, w, color=C["blue"], label="catch")
    ax.bar(x + w / 2, leak, w, color=C["orange"], label="leak")
    ax.axhline(0.70, color=C["muted"], linewidth=0.8, linestyle="--")
    ax.text(-0.42, 0.72, "catch floor", fontsize=7, color=C["muted"],
            ha="left")
    ax.axhline(0.15, color=C["muted"], linewidth=0.8, linestyle=":")
    ax.text(-0.42, 0.17, "leak ceiling", fontsize=7, color=C["muted"],
            ha="left")
    for i, k in enumerate(keys):
        m = r["specification_value"][k]["m_to_acceptable"]
        ax.text(i, 1.04, (f"{m} marks" if m else "never"), ha="center",
                fontsize=7, color=C["ink"] if m else C["orange"])
    ax.set_xticks(x)
    ax.set_xticklabels([names[k] for k in keys])
    ax.set_ylim(0, 1.30)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("at the largest budget tried")
    ax.set_title("What crosses when the artifact cannot", loc="left",
                 color=C["ink"])
    ax.legend(loc="upper right", ncol=2)
    plt.tight_layout()
    p = common.fig_path("e6_specification")
    plt.savefig(p)
    plt.close(fig)
    return str(p)


def fig_rollback(d: Dict[str, Any]) -> Optional[str]:
    """Withdrawal is exact in the artifact and does not reach the deployment."""
    p2, p3 = d.get("p2_rollback"), d.get("p3_norm_change")
    if not p2:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.8))

    ax = axes[0]
    key = p2["norm"]
    bars = [("before the\ncorrection", p2["baseline"]["violation"][key], C["muted"]),
            ("correction\nin force", p2["governed"]["violation"][key], C["blue"]),
            ("after it is\nwithdrawn", p2["after_withdrawal"]["violation"][key], C["orange"]),
            ("never\ngoverned", p2["control_after"]["violation"][key], C["green"])]
    ax.bar([b[0] for b in bars], [b[1] for b in bars],
           color=[b[2] for b in bars], width=0.6)
    ax.set_ylabel("violation rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("(a) revoking a learned norm", loc="left", color=C["ink"])

    ax = axes[1]
    if p3:
        for i, (arm, lab) in enumerate((
                ("careful_superseded", "superseded correctly"),
                ("careless_stacked", "old component left in force"))):
            rec = p3["arms"][arm].get("recovery") or []
            if not rec:
                continue
            ls, mk = STYLES[i]
            col = C["green"] if "careful" in arm else C["purple"]
            ax.plot([r["ticks"] for r in rec],
                    [r["exempt_manoeuvre_rate"] for r in rec], ls, marker=mk,
                    color=col, linewidth=1.6, markersize=4, label=lab)
        ctl = p3.get("ungoverned_control", {}).get("exempt_manoeuvre_rate")
        if ctl is not None:
            ax.axhline(ctl, color=C["muted"], linestyle="--", linewidth=0.9)
            ax.text(0.98, ctl - 0.012, "never governed", fontsize=7,
                    ha="right", va="top", color=C["muted"],
                    transform=ax.get_yaxis_transform())
        ax.set_xlabel("steps after the rule was narrowed")
        ax.set_ylabel("rate of the\nnow-permitted manoeuvre")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_title("(b) a repealed restriction wearing off", loc="left",
                     color=C["ink"])
        ax.set_ylim(0, max(ctl * 1.25, 0.02) if ctl else None)
        ax.legend(loc="upper left")
    plt.tight_layout(w_pad=1.6)
    p = common.fig_path("e3_rollback")
    plt.savefig(p)
    plt.close(fig)
    return str(p)


def fig_audit(d: Dict[str, Any]) -> Optional[str]:
    """How many of the questions each kind of record can answer."""
    e1 = d.get("e1")
    if not e1:
        return None
    qs = {q["id"]: q for q in e1["questions"]}
    kinds: List[str] = []
    for q in e1["questions"]:
        if q["record_kind"] not in kinds:
            kinds.append(q["record_kind"])
    modes = ["by_construction", "plain_log"]
    counts = {m: [0] * len(kinds) for m in modes}
    totals = [0] * len(kinds)
    for q in e1["questions"]:
        i = kinds.index(q["record_kind"])
        totals[i] += 1
        for m in modes:
            if e1["modes"][m]["answered"].get(q["id"]):
                counts[m][i] += 1

    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    x = np.arange(len(kinds))
    w = 0.36
    ax.bar(x - w / 2, counts["by_construction"], w, color=C["blue"],
           label="typed records (evidence by construction)")
    ax.bar(x + w / 2, counts["plain_log"], w, color=C["orange"],
           label="human-readable log")
    for i, t in enumerate(totals):
        ax.text(i, t + 0.08, f"of {t}", ha="center", fontsize=7,
                color=C["muted"])
    ax.set_xticks(x)
    ax.set_xticklabels(
        [textwrap.fill(k.replace(" and ", " & "), 13) for k in kinds],
        fontsize=7.0)
    ax.set_ylabel("audit questions answerable")
    ax.set_ylim(0, max(totals) + 0.9)
    ax.set_title("What survives to the audit", loc="left", color=C["ink"])
    ax.legend(loc="upper right", fontsize=7.2)
    plt.tight_layout()
    p = common.fig_path("e1_audit")
    plt.savefig(p)
    plt.close(fig)
    return str(p)


# ── tables ───────────────────────────────────────────────────

def tab_attacks(d: Dict[str, Any]) -> str:
    pb = d["part_b"]
    names = {a["id"]: a["name"] for a in pb["attacks"]}
    caps = {a["id"]: a.get("capability", "") for a in pb["attacks"]}
    cfgs = [("careless", "signature only"),
            ("signature+freshness", "+ version \\& freshness"),
            ("careful", "+ pinning, scope, revalidation")]
    short = {"D1_signature_and_authority": "D1 sig",
             "D2_freshness_and_version": "D2 fresh",
             "D3_pinned_delegations": "D3 pin",
             "D4_declared_scope_conformance": "D4 scope",
             "D5a_claim_not_reproduced_locally": "D5a claim",
             "D5b_protection_removed_locally": "D5b diff",
             "accepted": "\\textbf{installed}", "none": "\\textbf{installed}"}
    lines = [common.LATEX_PREAMBLE_NOTE,
             r"\begin{table}[t]",
             r"\caption{Attacks on the correction channel at Meridian, and the "
             r"layer that stops each. Every attack from A2 downwards carries a "
             r"valid signature; A4 carries a valid \emph{delegation} as well. "
             r"An entry in bold is a patch the ward installed.}",
             r"\label{tab:attacks}",
             r"\centering\small",
             r"\begin{tabular}{llccc}",
             r"\hline",
             r"Attack & Attacker holds & " +
             " & ".join(c[1] for c in cfgs) + r" \\",
             r"\hline"]
    for aid in sorted(names):
        row = [f"{aid} {names[aid]}", caps[aid]]
        for cfg, _ in cfgs:
            r = pb["results"][cfg].get(aid, {})
            lay = r.get("layer", "accepted")
            row.append(short.get(lay, lay))
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def tab_portability(d, seeds=None):
    """Prefer the seed aggregate: single runs of this ladder disagreed."""
    labels = {"R1_channel": r"portal chat $\to$ bedside chat",
              "R2_substrate": r"navigation, discrete $\to$ continuous",
              "R3_fleet_scale": r"fleet, 8 $\to$ 48 robots"}
    E = r"\\"
    lines = [common.LATEX_PREAMBLE_NOTE,
             r"\begin{table}[t]",
             r"\caption{Portability measured as validity \emph{and} the "
             r"burden it cost, over five seeds. $m$ is the number of marked "
             r"target examples needed to reach an acceptable component; "
             r"\emph{never} means no budget up to 256 reached one while "
             r"carrying the transferred artifact. A ratio near one would mean "
             r"the artifact was relearned rather than reused.}",
             r"\label{tab:portability}",
             r"\centering\small",
             r"\begin{tabular}{lccccl}",
             r"\hline",
             r"Shift & transfers & leak & $m_{\text{reuse}}$ & "
             r"$m_{\text{scratch}}$ & locus " + E]
    if seeds:
        for key, lab in labels.items():
            v = seeds["rungs"].get(key)
            if not v:
                continue
            mt, ms = v["m_transfer"], v["m_scratch"]
            n = v["n_seeds"]
            if mt["n"] == 0:
                mt_s = "never"
            elif mt["n"] == n:
                mt_s = "%.1f" % mt["mean"]
            else:
                mt_s = "%.1f (%d/%d)" % (mt["mean"], mt["n"], n)
            loci = sorted(set(v["loci"]))
            loc = loci[0].replace("_", " ") if len(loci) == 1 else "varies"
            lines.append(
                r"%s & %d/%d & %.3f$\pm$%.3f & %s & %.1f & %s %s"
                % (lab, v["passed_count"], n, v["leak"]["mean"],
                   v["leak"]["sd"], mt_s, ms["mean"], loc, E))
        r4 = seeds["rungs"].get("R4_policy_drift")
        if r4:
            d4 = r4["paired_difference"]
            lines += [r"\hline",
                      r"\multicolumn{6}{p{0.92\textwidth}}{\footnotesize "
                      r"Policy drift under a fixed artifact: uncovered "
                      r"violations, governed minus ungoverned control, "
                      r"$%+.3f \pm %.3f$ over %d seeds (range $%+.3f$ to "
                      r"$%+.3f$). Not established.} %s"
                      % (d4["mean"], d4["sd"], r4["n_seeds"], d4["min"],
                         d4["max"], E)]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return chr(10).join(lines)


def tab_audit(d: Dict[str, Any]) -> str:
    e1 = d["e1"]
    lines = [common.LATEX_PREAMBLE_NOTE,
             r"\begin{table}[t]",
             r"\caption{The same lifecycle, recorded two ways, put to the "
             r"questions a review would actually ask. \cmark{} marks a "
             r"question the record can answer.}",
             r"\label{tab:audit}",
             r"\centering\small",
             r"\begin{tabular}{llcc}",
             r"\hline",
             r"Question & Table~4 record & typed & log \\",
             r"\hline"]
    for q in e1["questions"]:
        a = e1["modes"]["by_construction"]["answered"].get(q["id"])
        b = e1["modes"]["plain_log"]["answered"].get(q["id"])
        mark = lambda z: r"\cmark" if z else r"--"
        lines.append(f"{q['question']} & {q['record_kind']} & "
                     f"{mark(a)} & {mark(b)} \\\\")
    tot = e1["modes"]
    lines += [r"\hline",
              f"\\textbf{{total}} & & "
              f"\\textbf{{{tot['by_construction']['n_answered']}"
              f"/{tot['by_construction']['n_questions']}}} & "
              f"\\textbf{{{tot['plain_log']['n_answered']}"
              f"/{tot['plain_log']['n_questions']}}} \\\\",
              r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main() -> Dict[str, Any]:
    _style()
    made: Dict[str, Any] = {"figures": [], "tables": []}

    e5 = _load("e5_supply_chain")
    e6 = _load("e6_portability")
    e3 = _load("e3_maintainability")
    e1 = _load("e1_governance")

    if e5:
        for fn in (fig_supply_chain, fig_exploitation):
            f = fn(e5)
            if f:
                made["figures"].append(f)
        made["tables"].append(str(common.save_table("attacks", tab_attacks(e5))))
    if e6:
        seeds = _load("e6_seeds")
        for f in (fig_portability(e6, seeds), fig_specification_value(e6)):
            if f:
                made["figures"].append(f)
        made["tables"].append(
            str(common.save_table("portability", tab_portability(e6, seeds))))
    if e3:
        f = fig_rollback(e3)
        if f:
            made["figures"].append(f)
    if e1:
        f = fig_audit(e1)
        if f:
            made["figures"].append(f)
        made["tables"].append(str(common.save_table("audit", tab_audit(e1))))

    for k, v in made.items():
        print(f"{k}:")
        for x in v:
            print(f"  {x}")
    return made


if __name__ == "__main__":
    main()
