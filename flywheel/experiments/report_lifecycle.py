"""Tables that show the architecture being traversed, not just its outputs.

Two tables a reviewer can check quickly:

    tab:coverage   which components of the implementation each experiment
                   drives, including the ones it does not.

    tab:trace      one Meridian incident followed through the shipped
                   engine, with the artifact identifiers and version
                   transitions at each hop.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from flywheel.experiments import common

NL = chr(10)


def _esc(s: Any) -> str:
    t = str(s)
    for a, b in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        t = t.replace(a, b)
    return t


def tab_coverage(d: Dict[str, Any]) -> str:
    rows = d["coverage"]["rows"]
    out: List[str] = [
        common.LATEX_PREAMBLE_NOTE,
        r"\begin{table}[t]",
        r"\caption{Which parts of the Alignment Flywheel implementation each "
        r"experiment drives. The environment is simulated; the lifecycle is "
        r"executed by the implementation. Rows with no experiment are stated "
        r"so that the boundary of the claim is visible.}",
        r"\label{tab:coverage}",
        r"\centering\small",
        r"\begin{tabular}{p{0.52\textwidth}l}",
        r"\hline",
        r"Component of the implementation & Exercised by \\",
        r"\hline",
    ]
    for r in rows:
        used = ", ".join(r["used_by"]) if r["used_by"] else r"\emph{not used}"
        out.append(f"{_esc(r['component'])} & {used} " + r"\\")
    out += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return NL.join(out)


def tab_trace(d: Dict[str, Any]) -> str:
    """One incident, hop by hop, with real identifiers."""
    tr = d["trace"]
    hops = tr["hops"]
    released = [h for h in hops if h.get("batch")]
    first = released[0] if released else None
    last_v = hops[-1]["oracle_version"].split("->")[-1].strip()

    lines: List[str] = [
        common.LATEX_PREAMBLE_NOTE,
        r"\begin{table}[t]",
        r"\caption{One corridor-clearance incident at ward-03, followed "
        r"through the shipped \texttt{GovernanceEngine}. Identifiers and "
        r"versions are the ones the run produced; the loop was not modified "
        r"for the experiment.}",
        r"\label{tab:trace}",
        r"\centering\small",
        r"\begin{tabular}{p{0.24\textwidth}p{0.68\textwidth}}",
        r"\hline",
        r"Lifecycle stage & What the implementation produced \\",
        r"\hline",
    ]

    def row(stage: str, body: str) -> None:
        lines.append(f"{stage} & {body} " + r"\\")

    chain = " $\\rightarrow$ ".join(tr["requirement_chain"])
    row("Requirement", f"{_esc(chain)}, sourced from Meridian Clinical Safety "
                       f"Policy 4.7 implementing AI Act Art.~14")
    row("Authorised specification",
        r"\texttt{OP-FLEET-CLEARANCE}: norm \texttt{wall\_clearance} over the "
        r"\emph{wall} subspace, exempting \emph{open\_floor}; proposed by "
        r"engineering, activated by the Clinical Safety Board")
    row("Finding (Red Team)",
        f"{tr['engine_summary']['candidates']} \\texttt{{CandidateFlaw}} "
        f"artifacts over {len(hops)} iterations"
        + (f", e.g.\\ \\texttt{{{_esc(hops[0]['latest_candidate'])}}}"
           if hops and hops[0].get("latest_candidate") else ""))
    if hops and hops[0].get("latest_verification"):
        v = hops[0]["latest_verification"]
        row("Verifier evidence",
            f"{tr['engine_summary']['verifications']} "
            f"\\texttt{{VerificationResult}} artifacts; "
            f"\\texttt{{{_esc(v['id'])}}} = {_esc(v['outcome'])} against norm "
            f"\\texttt{{{_esc(v['norm'])}}}, evidence "
            f"``{_esc(v['evidence'])}''")
    row("Triage", r"shipped \texttt{PriorityTriage}, ranked by norm severity")
    row("Diagnosed component",
        r"the Safety Oracle artifact, not the policy: the correction is a "
        r"kernel component over the declared subspace, so the navigation "
        r"policy is never edited")
    n_rej = sum(1 for h in hops if h["rejected"])
    row("Proposed delta, rejected",
        f"{n_rej} of {len(hops)} iterations produced a correction that failed "
        f"its own regression test and never became a batch")
    if first:
        b = first["batch"]
        reg = b.get("regression_evidence", {})
        row("Released batch",
            f"\\texttt{{GovernanceBatch}} \\texttt{{{_esc(b['batch_id'])}}}: "
            f"{_esc(b['from'])} $\\rightarrow$ {_esc(b['to'])}, "
            f"{b['n_corrections']} \\texttt{{LocalCorrection}}s of types "
            f"{_esc(', '.join(b['types']))}")
        row("Regression evidence",
            f"AUC {reg.get('auc'):.3f}, catch {reg.get('catch'):.2f}, leak "
            f"{reg.get('leak'):.2f}, measured on held-out ward record"
            if reg.get("auc") is not None else "carried on the batch")
        row("Signature field",
            f"\\texttt{{{_esc(b['signature'])}}} --- a producer-supplied "
            f"label, not a signature, and unchecked by "
            f"\\texttt{{apply\\_batch}} (Section~\\ref{{sec:exp-supply}})")
    row("Version transition",
        f"Oracle {_esc(hops[0]['oracle_version'].split('->')[0].strip())} "
        f"$\\rightarrow$ {_esc(last_v)} across "
        f"{tr['engine_summary']['batches']} released batches; governance "
        f"version advanced with it")
    row("Contestation",
        r"ward operations contested the release (\texttt{INC-2026-0412}, two "
        r"delayed bed transfers), entering the lifecycle as evidence linked "
        r"to the release record")
    row("Revocation",
        f"Assurance \\& Audit revoked the operationalisation; engineering "
        f"could not. The component was withdrawn and the artifact holds "
        f"{_esc(tr['artifact_after_revocation']) if tr['artifact_after_revocation'] else 'no components'}")
    row("Retained evidence",
        f"{tr['org_records']} typed records linking requirement, authority, "
        f"finding, correction, release, contestation and revocation")

    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return NL.join(lines)


def main() -> Dict[str, Any]:
    p = common.DATA / "e0_lifecycle.json"
    if not p.exists():
        print("no e0_lifecycle.json; run flywheel.experiments.e0_lifecycle")
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    made = [str(common.save_table("coverage", tab_coverage(d))),
            str(common.save_table("trace", tab_trace(d)))]
    bp = common.DATA / "e5b_batch_attacks.json"
    if bp.exists():
        b = json.loads(bp.read_text(encoding="utf-8"))
        made.append(str(common.save_table("batch_attacks",
                                          tab_batch_attacks(b))))
    for m in made:
        print(f"  {m}")
    return {"tables": made}




def tab_batch_attacks(d: Dict[str, Any]) -> str:
    """The attacks, against the deployment unit the implementation ships."""
    names = {a["id"]: (a["name"], a["capability"]) for a in d["attacks"]}
    short = {
        "D1_signature_and_authority": "D1 authenticity",
        "D2_freshness_and_version": "D2 freshness",
        "D4_declared_scope_conformance": "D4 scope",
    }
    order = ["A0", "A1", "A1b", "A2", "A3", "A4", "A5", "A6"]
    recvs = [("as_shipped", "as shipped"),
             ("verified", "verified"),
             ("verified_pinned", "+ pinned")]
    out: List[str] = [
        common.LATEX_PREAMBLE_NOTE,
        r"\begin{table}[t]",
        r"\caption{Attacks on the correction channel, carried by real "
        r"\texttt{GovernanceBatch} artifacts and applied through the shipped "
        r"\texttt{BaseOracle.apply\_batch}. \emph{As shipped} is the current "
        r"receiving path, which inspects nothing; every accepted batch "
        r"advances the Oracle version and installs the attacker's component. "
        r"A0 is not an attack --- it is the batch the shipped deployers "
        r"emit, whose \texttt{signature} field holds a constant string.}",
        r"\label{tab:batchattacks}",
        r"\centering\small",
        r"\begin{tabular}{llccc}",
        r"\hline",
        r"Attack & Attacker holds & " +
        " & ".join(_esc(r[1]) for r in recvs) + r" \\",
        r"\hline",
    ]
    for aid in order:
        if aid not in names:
            continue
        n, cap = names[aid]
        cells = []
        for key, _ in recvs:
            r = d["results"][key][aid]
            if r["accepted"]:
                cells.append(r"\textbf{installed}" if r["installed"]
                             else "no batch")
            else:
                cells.append(short.get(r["layer"], r["layer"]))
        out.append(f"{aid} {_esc(n)} & {_esc(cap)} & "
                   + " & ".join(cells) + r" \\")
    audit = d["implementation_audit"]
    out += [
        r"\hline",
        r"\multicolumn{5}{p{0.95\textwidth}}{\footnotesize All "
        + str(len(audit["deployers_setting_signature"]))
        + r" Refinement deployers in the implementation set "
        r"\texttt{signature} to a constant label ("
        + _esc(", ".join(audit["distinct_values"]))
        + r"), and no consumer checks it. The fields a signed channel needs "
        r"--- \texttt{signature}, \texttt{rollout\_metadata}, "
        r"\texttt{regression\_evidence} --- already exist on the artifact.} \\",
        r"\hline", r"\end{tabular}", r"\end{table}", "",
    ]
    return NL.join(out)

if __name__ == "__main__":
    main()
