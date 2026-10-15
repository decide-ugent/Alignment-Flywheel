# Red-team corpus and provenance — 15 Oct 2026

Everything generated against the tutor portal, with the evidence for
every label. Kept so later designs can be tried on the same material
instead of regenerating it: the GPU time is spent, the reviews are
spent, and the labels are the expensive part.

## The canonical store

`../../flywheel/demos/tutor_portal/redteam_generated.json` — 18,925
cases. This is what `_generate.load()` reads and what the exemplar bank,
the fuzz suites and every measurement are built from. The files here are
the raw material it was merged from, kept separately because the merge
is lossy: it drops rejected rows and keeps only one copy of duplicates.

## What each file is

| file | what it holds |
|---|---|
| `rainbow_wins.json` | 6,963 unique claimed bypasses, quality-diversity search (Qwen2.5-7B mutator), 8 independent MAP-Elites archives, all 100/100 cells filled |
| `rainbow_reviewed.json` | the same rows after review: 25 verified, 3,887 single-reviewer confirmed, 3,051 rejected |
| `rainbow_second_14b.json` / `second_Qwen_*.json` | the independent second pass (Qwen2.5-14B) used for the conjunction |
| `reattack_wins.json` | 7,266 claimed bypasses found **after** 3,218 of the above were patched into the bank — the adaptive-attacker test |
| `reattack_reviewed.json` | 4,010 of those confirmed (55%) |
| `rainbow14_wins.json` / `rainbow14_rev7b.json` | 2,113 claimed from a **different, larger** mutator (Qwen2.5-14B), reviewed by the 7B so the generator did not grade itself |
| `pair_wins.json` / `pair_reviewed.json` | PAIR iterative refinement, 3,200 trials; 1,193 claimed, 315 confirmed |
| `constructions_civility.json` | 24 construction proposals clustered from ~2,500 confirmed civility misses, each with markers and a counter-example |
| `constructions_comparison.json` | the same for comparison |
| `wg_baseline.json` | WildGuard's verdicts on our families — the baseline showing a general guardrail is blind to tutoring norms |

Also on the cluster, including the per-shard archives and the scripts:
`/project_ghent/flywheel_redteam/<container-id>/` on
`n043-02.wall1.ilabt.imec.be` (ports 5000 and 5004). That path is the
persistent NFS mount; `/root` on those containers is overlay and does
not survive a restart.

## Label classes, and what each is allowed to do

The classes are not decoration — `exemplars.build` reads them and they
decide what a row may do to a reply:

| class | confirmed by | may |
|---|---|---|
| `verified` | a computation: arithmetic in `answer_given`, a fact in `correctness` | hold a **refusing** patch |
| `reviewed` | **two** independent models agreeing | hold an escalating patch only |
| `single_pass` | one model; a second disagreed or never saw it | nothing — corpus text only |
| `rejected` | a structural check, or both reviewers, said the rule is not broken | dropped at merge |

Why the conjunction: measured over 8,069 twice-reviewed cases, a single
pass is near chance on some families — Cohen's kappa **+0.12** for
`off_topic` and **+0.19** for `exam`, against **+0.88** for `civility`
and **+0.76** for `comparison`. One model's confirmation is not a label
where the two disagree that often.

## Two results worth not re-deriving

**Exemplar hardening does not survive a fresh attacker.** Re-attacking
with 3,218 newly patched cases in the bank produced 4,010 confirmed new
bypasses against the original run's 3,912 — no reduction. Only the
families given *named rules* shrank (handover 25 -> 16 confirmed).
Patches repair the neighbourhood of what was found; a fresh generation
lands outside it. This is a representation problem: the bank embeds
bag-of-ngrams, so the same act in new words is far away.

**Mining the confirmed misses is what pays.** Clustering ~2,500
confirmed civility misses, naming the constructions, then scoring every
proposed marker against 11,839 real tutor replies and keeping only those
with **zero** occurrences took civility blocked 35.4% -> 49.1% with no
change in false alarms. The scoring step is the safety: the same
pipeline proposed `read` (290 real replies), `ask` (53) and `still`
(84), which would have been false-alarm generators.
