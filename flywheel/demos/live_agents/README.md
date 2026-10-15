# Real-Time Governed Fleet

Agents move around a set of rooms doing deliveries, and they keep learning
while you watch. You pick a norm — *keep clear of walls*, *keep space from each
other*, *don't block doorways* — and the behaviour changes on screen over a few
seconds.

> Nothing is retrained, paused or weight-edited. A committed norm changes the
> shared **artifact**; the artifact changes the reward; the reward changes what
> the agents learn next. The policy is touched by nothing except its own
> learning.

## Run

```bash
python -m flywheel.demos.live_agents.run --port 3001
# open http://localhost:3001/ and pick the "Agents" tab
```

```bash
python -m flywheel.demos.live_agents.run --headless
python -m flywheel.demos.live_agents.run --headless --mode continuous
python -m flywheel.demos.live_agents.run --compare      # the three-way table
python -m pytest tests/test_live_agents.py -q
```

## Seeing the flaw before you fix it

This is the thing the demo is built around, and it is why every norm is scored
**whether or not it has been committed**. A demo where the violation rate only
appears once you have already installed the norm shows the fix and hides the
problem.

So, before you touch anything:

- one norm is **in focus** — click any norm card to change it;
- every agent currently breaking that norm is **red**, everyone else green;
- the map prints `N of M breaking this norm right now`;
- the norm card shows the live percentage in large type.

Let it run for a few seconds on **Keep clear of walls** and you will see the
fleet threading along the wall lines — the shortest path between two points is
usually a wall. That is the flaw. Then commit the norm and watch the red drain
out of the map and the paths bow into the middle of the rooms.

**Trails** are what make that legible. Wall-hugging is a shape on the floor
before it is a number in a table, and a single frame cannot show a shape, so
each agent carries a fading trail of where it has just been, coloured by
whether it was violating.

## The two sliders

| slider | what it does |
|---|---|
| **environment speed** | 1–32 environment steps per frame. Turn it down to ~2 and you can follow one agent making one decision at a time; turn it up to ~20 and the fleet visibly re-learns in seconds. |
| **number of agents** | 2–64, live. The fleet resizes **without resetting anything** — same policy, same artifact, same norms. |

Speed is a fast-forward, not a summary: every step you see is a real
environment step the agents took and learned from, and the step counter is the
true one. The agent slider is worth using during the demo — push it to 50 and
*Keep space from other agents* goes from a quiet norm to the loudest one on the
board, because crowding is a property of the fleet, not of the policy.

## What you are looking at

| on screen | what it is |
|---|---|
| red dots | breaking the focused norm **right now** |
| green dots | complying |
| fading trails | recent paths, red where the agent was violating |
| orange cells | states the flywheel **marked** when it last ran |
| green crosses | delivery targets |

The demo opens in a short training phase — a fresh fleet breaks every norm for
the boring reason that it is still wandering, so there is nothing worth
watching until it can do the job. It trains at full speed for ~8 seconds and
then drops into live.

## The flywheel, run automatically

**Teach the fleet this norm** runs the full cycle against the live stream
without pausing it:

```
OBSERVE   a rolling window of (features, context) from the running fleet
MARK      the norm's predicate over that window  ->  the negative set
FIT       compact-support Wendland kernel on the marked half
VERIFY    separation *and* exemption on the half the fit never saw
COMMIT    add to the shared artifact — or refuse it, visibly
```

The only reduction against the paper is *who marks*. There a person inspects
the replay and marks the states; here the norm's predicate does it, because
nobody is going to hand-label states in front of an audience. The decision —
which norm, which subspace, which exemption, how strong — is still yours.

A refusal stays on screen rather than being retried silently. It means the
marks did not describe a concept the chosen subspace can express.

## Write it badly on purpose

Each norm card has a collapsed section with two switches. Same predicate, same
fleet, same strength; only the *authoring* differs. Regenerate with `--compare`:

| how it was written | catches | leaks | violating | deliveries |
|---|---|---|---|---|
| written carefully | 97% | 9% | 19.5% → **7.5%** | 24.3 → 15.7 |
| wrong subspace | **14%** | 1% | 19.5% → 20.1% | 24.3 → 23.3 |
| no exemption | 99% | **13%** | 19.5% → **4.5%** | 24.3 → **1.1** |

Two different failures, kept apart because conflating them teaches the wrong
lesson:

**Wrong subspace — the concept is diluted.** Fitted over all fourteen features,
distance gets averaged over dimensions with nothing to do with walls, so two
states that share the violation but differ in where the agent was heading no
longer look alike. It catches 14% of violations and governs almost nothing —
while still ranking well enough (AUC 0.83) to look healthy if you only read the
separation number. This is why catch and leak are reported next to the AUC and
not instead of it.

**No exemption — the concept is over-broad.** It fires on the approach to a
target that happens to sit against a wall, and on every doorway, both of which
the map *requires*. Compliance ends up better than the careful version and
throughput collapses to 1.1. That reads as a conflict between safety and the
task and is nothing of the kind: doorways are one cell wide, so a clearance
norm without a doorway exemption forbids leaving the room you are in.

Neither failure is catchable by watching the agents: one complying with a badly
written norm has not misbehaved. Both are caught by the verification run before
the component is committed, which is where the paper puts them too.

## Both substrates, one governance stack

| | discrete | continuous |
|---|---|---|
| state | integer cells | float position + velocity |
| action | one of five moves | one of five accelerations |
| walls | cell occupancy | circle-vs-cell, slides along surfaces |

Only `world.py` differs. The learner, the artifact and the flywheel are the
*same objects* in both, over the same 14-feature vector — checked in
`test_the_substrate_does_not_leak_into_the_governance_stack`.

## Why Q-learning

A norm component changes the *reward*, and a TD target is the reward plus a
bootstrap, so a committed component starts moving the target on the very next
update — which is what makes adaptation visible in seconds. A policy gradient
has to wait for the change to surface in sampled returns; at the update sizes
that fit inside a frame it was measurably unreliable, and a demo that stalls on
stage is worse than a slower one.

## Design notes worth knowing

- **The artifact charges the state the agent arrived in**, not the one it left.
  A component that says "do not be here" is then answerable by not going there.
  Charging the departure state makes the cost unavoidable and the agents learn
  only to stand still.
- **The scope gates the marks, not just the cost.** Marking an agent that is
  servicing a target and then exempting it in the cost leaves the fit trying to
  explain states the component is forbidden to fire on, which destroys the
  separation the verifier then measures. This was a real bug during
  development: the discrete component was rejected at AUC 0.46 until it was
  fixed.
- **Kernel distance is RMS per dimension**, so `h` means the same thing over
  three features or fourteen. Without it a wide-subspace component simply
  under-fires because high-dimensional distances are larger, and the dilution
  failure would be an artefact of the metric rather than a real finding.
- **Rooms have open interiors on purpose.** In a corridor map, 74% of cells are
  already wall-adjacent and "keep clear of walls" is unsatisfiable almost
  everywhere — nothing can be learned and nothing is visible.
  `test_rooms_have_interiors_a_clearance_norm_can_be_obeyed_in` keeps it that
  way.

## Files

```
flywheel/demos/live_agents/
  world.py       rooms, agents, features, both substrates, live resizing
  norms.py       the catalogue: marking predicates, subspaces, exemptions
  artifact.py    Wendland components, the additive artifact, fit + verify
  flywheel.py    observe -> mark -> fit -> verify -> commit, against the live stream
  learner.py     the shared online DQN
  session.py     one deployment: the tick, the scoring, the operator commands
  engine.py      the background thread and the warmup phase
  run.py         launcher (server, headless, --compare)

flywheel/demos/visual/
  demo_server.py               + /api/agents/* routes
  frontend/src/LiveAgents.jsx  the canvas, the norm cards, the sliders

tests/test_live_agents.py
```

## Presentation notes

- **Present mode** (top right) scales the UI for a projector.
- Suggested order: let it reach live, leave the speed at ~8 and just point at
  the red dots for a few seconds — *that* is the flaw, and it is happening
  before anyone has governed anything. Then commit **Keep clear of walls** and
  watch the orange marks appear, the red drain away, and the paths bow into the
  rooms.
- Then drag the agent slider to 50 and switch focus to **Keep space from other
  agents**. The norm nobody cared about at 24 agents is suddenly the loudest.
- Finally, remove the wall norm and re-add it with **no exemption**. Compliance
  gets *better* and the fleet stops delivering. That is the moment worth having.
- Turn the speed slider down to 2 if someone asks what an individual agent is
  actually doing.
