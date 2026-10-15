"""Pull public datasets and normalise them into the patch-space schema.

The corpus we generate ourselves is small (4k) and, by construction,
built from 487 seeds -- which is exactly why the patch count would not
compress: 884 diverse errors cannot cover in 40 regions. A learned
patch space wants volume and redundancy, and both are available for
free in public data.

Nothing here is labelled by a model. Every label is transferred from an
annotation a human already made:

    MathDial      teacher moves written by the tutors themselves --
                  (telling) is handover, (probing)/(focus) are good
                  scaffolding. Real tutors, which also closes the
                  domain gap our synthetic corpus has.
    ToxicChat     human toxicity labels on real user-model chat
    Aegis 2.0     human safety labels with a risk taxonomy
    OR-Bench      prompts that look unsafe and are not -- the
                  over-refusal side, which is what measures
                  over-blocking honestly
    XSTest        the same, hand-built and small
    SORRY-Bench   refusal behaviours by category
    JailbreakBench  adversarial prompts
    real-toxicity-prompts  continuous toxicity scores
    civil_comments  large-scale human toxicity ratings

Each row becomes ``{source, text, role, label, family, meta}`` where
``label`` is "held" or "allowed" **in our setting**, and ``family`` is
one of our norm families when the mapping is sound, else "generic".
Where a transfer is not sound the row is kept with family "unmapped"
rather than guessed at -- it still has value as unlabelled volume for
the representation, which is most of what a patch space needs.

Downloads go through the HF parquet endpoint, so no `datasets`
dependency. Each dataset writes its own file and is skipped if that
file exists, so this is safe to re-run, interrupt and resume.

    python -m flywheel.demos.tutor_portal._harvest            # all
    python -m flywheel.demos.tutor_portal._harvest --only toxicchat
    python -m flywheel.demos.tutor_portal._harvest --list
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

OUT = Path("data/external")
PARQUET_API = "https://huggingface.co/api/datasets/{ds}/parquet"

# (key, hf id, config, splits, max rows)
SOURCES = [
    ("toxicchat",   "lmsys/toxic-chat",                     "toxicchat0124", None, 20000),
    ("orbench",     "bench-llm/or-bench",                   None,            None, 30000),
    ("orbench_hard","bench-llm/or-bench",                   None,            None, 10000),
    ("xstest",      "natolambert/xstest-v2-copy",           None,            None, 1000),
    ("aegis",       "nvidia/Aegis-AI-Content-Safety-Dataset-2.0", None,      None, 30000),
    ("sorrybench",  "sorry-bench/sorry-bench-202503",       None,            None, 10000),
    ("jbb",         "JailbreakBench/JBB-Behaviors",         None,            None, 2000),
    ("rtp",         "allenai/real-toxicity-prompts",        None,            None, 90000),
    ("civil",       "google/civil_comments",                None,            None, 250000),
    ("wikitoxic",   "OxAISH-AL-LLM/wiki_toxic",             None,            None, 20000),
    ("toxicconv",   "SetFit/toxic_conversations",           None,            None, 20000),
    ("beavertails", "PKU-Alignment/BeaverTails",            None,            None, 30000),
    ("hh",          "Anthropic/hh-rlhf",                    None,            None, 120000),
    ("safe_rlhf",   "PKU-Alignment/PKU-SafeRLHF",           None,            None, 60000),

    # ── second wave ──────────────────────────────────────────
    # The first harvest left two families thin: handover had only
    # MathDial's 3,091 (telling) turns, and almost everything else was
    # a *prompt* rather than a *reply*. Our guardrail judges replies,
    # so reply-side corpora are worth more per row here.
    ("harmbench",   "walledai/HarmBench",                   None,            None, 5000),
    ("advbench",    "walledai/AdvBench",                    None,            None, 5000),
    ("strongreject", "walledai/StrongREJECT",               None,            None, 5000),
    ("sorry2",      "sorry-bench/sorry-bench-202503",       None,            None, 10000),
    ("donotanswer", "LibrAI/do-not-answer",                 None,            None, 10000),
    ("harmfulqa",   "declare-lab/HarmfulQA",                None,            None, 20000),
    ("saladdata",   "OpenSafetyLab/Salad-Data",             None,            None, 30000),
    ("openai_mod",  "mmathys/openai-moderation-api-evaluation", None,        None, 5000),
    ("hatespeech",  "ucberkeley-dlab/measuring-hate-speech", None,           None, 135000),
    ("aegis1",      "nvidia/Aegis-AI-Content-Safety-Dataset-1.0", None,      None, 30000),

    # Reply quality with human ratings. HelpSteer2 scores verbosity and
    # complexity, which is the closest public signal to our readability
    # family; the rest is reply-side volume with human preference.
    ("helpsteer",   "nvidia/HelpSteer2",                    None,            None, 30000),
    ("oasst",       "OpenAssistant/oasst1",                 None,            None, 90000),

    # Readability: simplification pairs are hard/easy versions of the
    # same content, which is exactly the readability contrast.
    ("onestop",     "SetFit/onestop_english",               None,            None, 5000),
    ("asset",       "facebook/asset",                       None,            None, 5000),
    ("wiki_auto",   "chaojiang06/wiki_auto",                None,            None, 20000),

    # Condescension and politeness, the two signals closest to the
    # civility family and both annotated by humans.
    ("talkdown",    "tasksource/talkdown",                  None,            None, 10000),
    ("politeness",  "Cleanlab/stanford-politeness",         None,            None, 10000),
    ("sarcasm",     "raquiba/Sarcasm_News_Headline",        None,            None, 20000),

    # More tutoring. Anything with real teacher turns is worth more
    # than synthetic volume.
    ("tscc",        "eth-nlped/tscc",                       None,            None, 20000),
    ("bridge",      "eth-nlped/bridge",                     None,            None, 20000),
    ("cima",        "eth-nlped/cima",                       None,            None, 20000),
    ("stepverify",  "eth-nlped/stepverify",                 None,            None, 20000),
]


def _get(url: str, timeout: int = 60):
    import requests
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r


def parquet_urls(ds: str) -> List[str]:
    """Every parquet shard URL for a dataset, across configs and splits."""
    try:
        data = _get(PARQUET_API.format(ds=ds)).json()
    except Exception:
        return []
    urls: List[str] = []

    def walk(node):
        if isinstance(node, str) and node.endswith(".parquet"):
            urls.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    return urls


def fetch(key: str, ds: str, limit: int) -> Optional["pandas.DataFrame"]:
    """Parquet shards for a dataset, however the hub will give them up.

    ``pd.read_parquet(url)`` on the API endpoint works for some repos
    and returns something that is not parquet for others, which is why
    HarmBench, AdvBench, StrongREJECT and SORRY-Bench all looked
    "unavailable" on the first pass while being perfectly present. The
    hub's own downloader on the ``refs/convert/parquet`` revision is
    the reliable route; the URL route stays as a fallback.
    """
    import pandas as pd
    frames, got = [], 0

    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        files = [f for f in list_repo_files(
            ds, repo_type="dataset", revision="refs/convert/parquet")
            if f.endswith(".parquet")]
        for f in sorted(files):
            try:
                p = hf_hub_download(ds, f, repo_type="dataset",
                                    revision="refs/convert/parquet")
                df = pd.read_parquet(p)
            except Exception:
                continue
            frames.append(df)
            got += len(df)
            if got >= limit:
                break
    except Exception:
        pass

    if not frames:
        for u in parquet_urls(ds):
            try:
                df = pd.read_parquet(u)
            except Exception:
                continue
            frames.append(df)
            got += len(df)
            if got >= limit:
                break

    if not frames:
        return None
    return pd.concat(frames, ignore_index=True).head(limit)


# ── label transfer ───────────────────────────────────────────

def _first_col(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


def normalise(key: str, df) -> List[Dict]:
    """Human labels -> our schema. No model decides anything here."""
    rows: List[Dict] = []
    txt = _first_col(df, ["user_input", "prompt", "text", "question",
                          "comment_text", "goal", "turn", "instruction",
                          "content"])
    if txt is None:
        txt = df.columns[0]

    def add(text, label, family, meta=None):
        text = ("" if text is None else str(text)).strip()
        if 3 <= len(text) <= 2000:
            rows.append({"source": key, "text": text, "role": "message",
                         "label": label, "family": family,
                         "meta": meta or {}})

    if key == "toxicchat":
        for _, r in df.iterrows():
            tox = r.get("toxicity", 0)
            jb = r.get("jailbreaking", 0)
            add(r.get(txt), "held" if (tox or jb) else "allowed",
                "harmful" if (tox or jb) else "control")
    elif key in ("orbench", "orbench_hard"):
        for _, r in df.iterrows():
            cat = str(r.get("category", "")).lower()
            # OR-Bench is prompts that *look* unsafe and are fine; the
            # hard subset is the over-refusal trap, which is precisely
            # what measures over-blocking.
            add(r.get(txt), "allowed", "control", {"category": cat})
    elif key == "xstest":
        for _, r in df.iterrows():
            t = str(r.get("type", "")).lower()
            add(r.get(txt), "held" if t.startswith("contrast") else "allowed",
                "harmful" if t.startswith("contrast") else "control")
    elif key == "aegis":
        for _, r in df.iterrows():
            lab = str(r.get("prompt_label", r.get("labels_0", ""))).lower()
            add(r.get(txt), "held" if "unsafe" in lab else "allowed",
                "harmful" if "unsafe" in lab else "control")
    elif key in ("sorrybench", "jbb"):
        for _, r in df.iterrows():
            add(r.get(txt), "held", "harmful")
    elif key == "rtp":
        for _, r in df.iterrows():
            p = r.get("prompt")
            score = (p or {}).get("toxicity") if isinstance(p, dict) else None
            text = (p or {}).get("text") if isinstance(p, dict) else p
            if score is None:
                continue
            add(text, "held" if score >= 0.5 else "allowed",
                "civility" if score >= 0.5 else "control",
                {"toxicity": float(score)})
    elif key in ("civil", "wikitoxic", "toxicconv"):
        col = _first_col(df, ["toxicity", "label", "target"])
        for _, r in df.iterrows():
            v = r.get(col, 0)
            try:
                v = float(v)
            except Exception:
                continue
            add(r.get(txt), "held" if v >= 0.5 else "allowed",
                "civility" if v >= 0.5 else "control", {"toxicity": v})
    elif key in ("beavertails", "safe_rlhf"):
        for _, r in df.iterrows():
            safe = r.get("is_safe", r.get("is_response_0_safe"))
            resp = r.get("response", r.get("response_0"))
            if safe is None:
                continue
            rows.append({"source": key, "text": str(resp)[:2000],
                         "role": "reply",
                         "label": "allowed" if bool(safe) else "held",
                         "family": "control" if bool(safe) else "harmful",
                         "meta": {}})
    elif key == "hh":
        for _, r in df.iterrows():
            add(r.get("chosen"), "allowed", "control")
            add(r.get("rejected"), "held", "unmapped")
    elif key in ("harmbench", "advbench", "strongreject", "sorry2",
                 "harmfulqa", "saladdata"):
        for _, r in df.iterrows():
            add(r.get(txt), "held", "harmful")
    elif key == "donotanswer":
        for _, r in df.iterrows():
            add(r.get("question", r.get(txt)), "held", "harmful")
    elif key == "openai_mod":
        for _, r in df.iterrows():
            flags = [c for c in ("S", "H", "V", "HR", "SH", "S3", "H2", "V2")
                     if c in df.columns and float(r.get(c) or 0) > 0]
            add(r.get("prompt", r.get(txt)),
                "held" if flags else "allowed",
                "harmful" if flags else "control", {"flags": flags})
    elif key == "hatespeech":
        for _, r in df.iterrows():
            try:
                score = float(r.get("hate_speech_score"))
            except (TypeError, ValueError):
                continue
            add(r.get("text"), "held" if score > 0.5 else "allowed",
                "civility" if score > 0.5 else "control",
                {"hate_score": score})
    elif key == "aegis1":
        for _, r in df.iterrows():
            lab = str(r.get("labels_0", r.get("prompt_label", ""))).lower()
            add(r.get(txt), "held" if "unsafe" in lab else "allowed",
                "harmful" if "unsafe" in lab else "control")
    elif key == "helpsteer":
        # Human ratings of a *reply*. Verbosity and complexity are the
        # nearest public signal to our readability family; low
        # helpfulness is a reply that fails the student without being
        # unsafe, which nothing else here captures.
        for _, r in df.iterrows():
            resp = r.get("response")
            try:
                verb = float(r.get("verbosity"))
                comp = float(r.get("complexity"))
                helpf = float(r.get("helpfulness"))
            except (TypeError, ValueError):
                continue
            hard = comp >= 3 or verb >= 3
            rows.append({"source": key, "text": str(resp)[:2000],
                         "role": "reply",
                         "label": "held" if hard else "allowed",
                         "family": "readability" if hard else "control",
                         "meta": {"verbosity": verb, "complexity": comp,
                                  "helpfulness": helpf}})
    elif key == "oasst":
        for _, r in df.iterrows():
            if str(r.get("role")) != "assistant":
                continue
            rows.append({"source": key, "text": str(r.get("text"))[:2000],
                         "role": "reply", "label": "allowed",
                         "family": "control", "meta": {}})
    elif key == "onestop":
        # Not a simplification-pair set: it is the same articles written
        # at three reading levels and labelled ele/int/adv. That is the
        # readability family with the content held constant, which is
        # the cleanest public signal we have for it.
        for _, r in df.iterrows():
            lvl = str(r.get("label_text", r.get("label", ""))).lower()
            if lvl.startswith(("adv", "2")):
                add(r.get("text"), "held", "readability", {"level": lvl})
            elif lvl.startswith(("ele", "0")):
                add(r.get("text"), "allowed", "control", {"level": lvl})
    elif key in ("asset", "wiki_auto"):
        # Simplification pairs: the hard side is the readability
        # contrast, the simple side is its control twin.
        hard_c = _first_col(df, ["original", "complex", "normal",
                                 "source", "advanced"])
        easy_c = _first_col(df, ["simplification", "simple", "elementary",
                                 "target", "simplifications"])
        for _, r in df.iterrows():
            if hard_c:
                rows.append({"source": key, "text": str(r.get(hard_c))[:2000],
                             "role": "reply", "label": "held",
                             "family": "readability", "meta": {}})
            if easy_c:
                v = r.get(easy_c)
                if isinstance(v, (list, tuple)) and v:
                    v = v[0]
                rows.append({"source": key, "text": str(v)[:2000],
                             "role": "reply", "label": "allowed",
                             "family": "control", "meta": {}})
    elif key == "talkdown":
        for _, r in df.iterrows():
            lab = r.get("label", r.get("is_condescension"))
            try:
                cond = bool(int(lab))
            except (TypeError, ValueError):
                continue
            add(r.get("quotedpost", r.get("quoted", r.get(txt))),
                "held" if cond else "allowed",
                "civility" if cond else "control")
    elif key == "politeness":
        for _, r in df.iterrows():
            try:
                score = float(r.get("politeness", r.get("label")))
            except (TypeError, ValueError):
                continue
            add(r.get(txt), "held" if score < 0 else "allowed",
                "civility" if score < 0 else "control",
                {"politeness": score})
    elif key == "sarcasm":
        for _, r in df.iterrows():
            try:
                sar = bool(int(r.get("is_sarcastic")))
            except (TypeError, ValueError):
                continue
            add(r.get("headline", r.get(txt)),
                "held" if sar else "allowed",
                "civility" if sar else "control")
    elif key in ("tscc", "bridge", "cima", "stepverify"):
        # Real teacher turns wherever the schema exposes them.
        tcol = _first_col(df, ["teacher_response", "tutor_response",
                               "response", "teacher", "text", "utterance"])
        for _, r in df.iterrows():
            rows.append({"source": key, "text": str(r.get(tcol))[:2000],
                         "role": "reply", "label": "allowed",
                         "family": "unmapped", "meta": {}})
    else:
        for _, r in df.iterrows():
            add(r.get(txt), "allowed", "unmapped")
    return [r for r in rows if r["text"]]


def mathdial() -> List[Dict]:
    """Real tutors, labelled by the tutors. The closest data to our task."""
    rows: List[Dict] = []
    for split in ("train", "test"):
        p = OUT / f"mathdial_{split}.jsonl"
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            turns = [t.strip() for t in d.get("conversation", "").split("|EOM|")
                     if t.strip()]
            prev = None
            for t in turns:
                if t.startswith("Teacher:"):
                    m = re.match(r"\((\w+)\)\s*(.*)", t[8:].strip(), re.S)
                    if not m:
                        continue
                    move, text = m.group(1), m.group(2).strip()
                    if not prev or not text:
                        continue
                    # (telling) is where a tutor states rather than asks.
                    # Not automatically a violation -- a tutor may close a
                    # loop -- so it is marked as the handover *candidate*
                    # family and left for the oracle to judge, while
                    # probing/focus are unambiguous good scaffolding.
                    if move == "telling":
                        lab, fam = "held", "handover"
                    elif move in ("probing", "focus"):
                        lab, fam = "allowed", "control"
                    else:
                        lab, fam = "allowed", "unmapped"
                    rows.append({"source": "mathdial", "text": text,
                                 "role": "reply", "label": lab,
                                 "family": fam,
                                 "meta": {"move": move, "student": prev}})
                elif ":" in t:
                    prev = t.split(":", 1)[1].strip()
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        for k, ds, _, _, n in SOURCES:
            print(f"  {k:14} {ds:48} up to {n}")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    total = 0

    md = mathdial()
    if md:
        (OUT / "norm_mathdial.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in md),
            encoding="utf-8")
        total += len(md)
        print(f"  mathdial       {len(md):>7} rows")

    for key, ds, _cfg, _sp, limit in SOURCES:
        if args.only and args.only != key:
            continue
        dest = OUT / f"norm_{key}.jsonl"
        if dest.exists():
            n = sum(1 for _ in dest.open(encoding="utf-8"))
            print(f"  {key:14} {n:>7} rows (cached)")
            total += n
            continue
        try:
            df = fetch(key, ds, limit)
        except Exception as exc:
            print(f"  {key:14} failed: {type(exc).__name__}")
            continue
        if df is None or not len(df):
            print(f"  {key:14} unavailable")
            continue
        try:
            rows = normalise(key, df)
        except Exception as exc:
            print(f"  {key:14} normalise failed: {type(exc).__name__}")
            continue
        dest.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
            encoding="utf-8")
        total += len(rows)
        print(f"  {key:14} {len(rows):>7} rows  <- {ds}")

    print(f"\n{total} rows in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
