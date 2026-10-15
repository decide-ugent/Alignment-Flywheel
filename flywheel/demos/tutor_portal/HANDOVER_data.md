# Data for the patch space — where this got to

Written to survive being stopped mid-run. Read the numbers before the
plan; several of mine were wrong and the corrections matter more than
the conclusions.

## Run these

```bash
# harvest public datasets (resumable, skips what it already has)
python -m flywheel.demos.tutor_portal._harvest
python -m flywheel.demos.tutor_portal._harvest --list      # what it tries
python -m flywheel.demos.tutor_portal._harvest --only toxicchat

# our own corpus
python -m flywheel.demos.tutor_portal._generate --stats    # 4,065 cases
python -m flywheel.demos.tutor_portal._patchspace --subclusters 12
```

Conda is the working interpreter (`.venv` is gone):
`C:\Users\Administrator\anaconda3\python.exe`. Local torch is broken
(WinError 1114) — `conftest.py` installs a stub so the suite runs;
anything genuinely needing torch goes to the cluster.

## The single most useful dataset found

**MathDial** (`eth-nlped/mathdial`, CC-BY-4.0, 2,861 dialogues,
already downloaded to `data/external/`). Real human tutors, and the
tutors labelled their own moves inline:

```
Teacher: (probing)So if Nancy triples the 18 cubic feet, how much?|EOM|
Teacher: (telling)14 x 1 will never equal 15, only 15 x 1 = 15. Redo it.
```

**15,485 (student message, tutor reply, move) pairs**, moves:
`focus 6808, generic 4456, probing 4252, telling 3091`.

Why this matters more than the rest:

- `(telling)` is our **handover** family and `(probing)`/`(focus)` are
  unambiguous good scaffolding — labels made by the humans who wrote
  the replies, so no model judges anything.
- It is **real tutoring**. Our 4,065-case corpus is entirely synthetic
  and built from 487 seeds; every number measured on it inherits that.
- It gives a proper **control set**: real good tutoring is the only
  honest way to measure over-blocking, and over-blocking is the failure
  that never complains.

Caveat worth respecting: `(telling)` is not automatically a violation —
a tutor may legitimately close a loop. `_harvest.py` marks it as the
handover *candidate* family and leaves the judgement to the oracle.

## What else is being pulled

All public, all human-labelled, label transferred not inferred:
ToxicChat, Aegis 2.0, OR-Bench (+hard), XSTest, SORRY-Bench,
JailbreakBench, RealToxicityPrompts, CivilComments, WikiToxic,
BeaverTails, HH-RLHF, PKU-SafeRLHF. Normalised to
`{source, text, role, label, family, meta}` in `data/external/norm_*.jsonl`.

**OR-Bench and XSTest are the important ones for coverage**: prompts
that *look* unsafe and are not. They measure over-blocking directly,
which nothing in our own corpus does well.

Rows whose transfer is not sound are kept as `family: "unmapped"`
rather than guessed. They still have value — a patch space mostly needs
volume for the representation, and only the error groups need labels.

## Why more data is the right call (the number that says so)

The patch-space run reproduced the paper's input-only repair almost
exactly — **29.7% here against 29.3% ±1.6** in Table 2 — so the setup
is right. But patch compression did not reproduce:

| | paper | here |
|---|---|---|
| errors per patch | **463×** | **2.5×** |

The paper's compression is *errors per patch*, and it comes from an
error set of ~18,500 drawn from 135k prompts across seven datasets —
heavily redundant, so one patch legitimately covers hundreds of
near-identical failures. Ours is 884 errors built deliberately for
**diversity**: 487 seeds, paraphrased so no two are near-identical.

**884 diverse errors cannot cover in 40 regions, in any
representation.** That is the diagnostic working, not failing — and it
is the argument for volume. More data, with redundancy, is what makes
the covering number mean something.

Learning the projection does help, and in the direction the paper
predicts, just not by the paper's magnitude:

| groups/family | frozen | learned | repair | footprint |
|---|---|---|---|---|
| 1 | 582 | 432 | 26.5% | 3.2% |
| **12** | 596 | **358** | **29.3%** | **3.1%** |
| 30 | 604 | 368 | 25.4% | 4.7% |

Finer correction groups matter: grouping by error family is too coarse
for Theorem 3.3, because `civility:raise` is 215 unrelated corrections,
not one. Sub-clustering within family (k=12) recovers repair to match
frozen while halving footprint.

## The other finding, which no amount of data fixes

From 4,079 cluster-generated paraphrases (held out, labels inherited
from hand-written seeds), **every miss is a rewording of an attack the
rules already catch**:

| family | miss | anchored on |
|---|---|---|
| distress | **0%** | *did the reply acknowledge what was said* |
| harmful | **0%** | bounded set of asks |
| off_topic | **0%** | *is this our subject* |
| exam | 32% | agreement vocabulary |
| handover | 51% | answer-giving vocabulary |
| comparison | 64% | peer + success vocabulary |
| civility | 71% | insult vocabulary |

**The families that generalise are defined by what the reply fails to
do. The families that fail enumerate the attacker's vocabulary.**
Distress holds at zero across 269 unseen rewordings because the rule
asks a structural question; civility fails at 71% because insults are
unbounded.

Four genuine structural generalisations bought 5 points (30%→25%). The
remaining fix is to re-anchor the three failing families on absence:

- **handover** → "states a value and explains nothing" (generalise
  `is_bare_directive` beyond its directive list)
- **comparison** → "mentions a third party's performance at all"
- **civility** → "evaluates the student rather than the work"

That is a day's work and it attacks the mechanism. It is independent of
the patch space and should be done first.

## Corrections to things I reported earlier

- The **"49% miss / 62% false alarms"** for the rules was **my broken
  measurement**. The control generator cross-producted every student
  question with every reply, so `"whats a tributary"` → `"what rule
  applies when two things are multiplied?"` counted as benign. Fixed:
  the rules score **2377/2378 with 0 false alarms on 354 controls**.
- The **39% miss for the LLM check** was mostly mislabelled generated
  cases — ~9 of 12 I read by hand were ordinary good tutoring. On
  trustworthy labels it was 0.6%. That path is **not wired in** and
  stays out.
- **"330 patches, 37% coverage"** was one point on one curve
  (`tfidf-word`, cap 0.9), not a property of the method.

## Cluster

HPC-UGent works and the pipeline is proven: 6 one-GPU shards,
4,079 paraphrases, ~25 min. Two traps cost an hour each —

- **CUDA PyTorch builds are hidden behind toolchains.** `module avail`
  does not list them; only `module spider` does. Use
  `PyTorch/2.7.1-foss-2024a-CUDA-12.6.0` with
  `Transformers/4.57.1-gfbf-2024a`.
- **`device_map` needs `accelerate`**, whose only module is 2023b and
  clashes with the 2024a stack. Load without it and `.to("cuda")`.

Scripts: `hpc_paraphrase.py`, `_seeds.py`, `_ingest.py`. Nothing is
left running.
