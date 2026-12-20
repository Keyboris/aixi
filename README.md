# AIXI

A from-scratch implementation of the machinery behind **AIXI** — Hutter's universal
artificial intelligence agent — built bottom-up in pure Python with no dependencies.

AIXI is uncomputable: evaluating its universal mixture means simulating every program,
including the ones that never halt. This repo builds a time- and length-bounded
approximation: programs are limited to `l` bits and each runs for at most `t` steps per
cycle. That is Hutter's bounded mixture AIξ^tl, the stepping stone to the AIXI*tl*
algorithm, which additionally searches for proofs of each policy's value. It is built
starting from the Turing machine and working up:

```
TuringMachine  ->  Encoder  ->  UniversalTuringMachine  ->  SolomonoffPredictor  ->  Agent
                                       |                                            (expectimax)
                                       +-->  bounded_kolmogorov
```

The predictor is action-conditional: given the history and a candidate action it gives a
distribution over the next percept. An expectimax agent plans over it, and learns to act
optimally in the deterministic toy environments in `environments.py` from a sampled prior.

## Contents

| File | What it does |
| --- | --- |
| `turing_machine.py` | Single-tape deterministic TM over a flattened transition table. Emits an output bit stream alongside the tape. |
| `encoder.py` | Serialises a `TuringMachine` to a binary string — the "program" the UTM runs. |
| `universal_turing_machine.py` | Decodes a binary string back into a machine and runs it. Also holds a shortest-first enumerator over all bit strings. |
| `bounded_kolmogorov.py` | Computes `K_{l,t}(x)`: the length of the shortest program under `l` bits that outputs `x` within `t` steps. |
| `TMEnumerator.py` | Stratified Monte Carlo sampler over the hypothesis space, with exact integer mass arithmetic and diagnostics. |
| `solomonoff_predictor.py` | The universal mixture: samples programs, keeps each as a live machine advanced one cycle at a time, predicts the next percept for any action (`predict`), and filters by consistency with what really happened (`update`). Plain sequence prediction (`predict_next`) is the no-action special case. |
| `agent.py` | Exact expectimax over the surviving programs, and an agent loop (plan, act, condition the model on the percept). |
| `environments.py` | Toy environments behind one interface (`step(action) -> (observation, reward)`, fixed bit widths, percept codec): `DeterministicBandit`, `ArmThenCollect`, `CoinFlip`. |
| `test_predictor.py`, `test_environments.py`, `test_agent.py` | Tests (`python -m pytest`, or run any file directly). |
| `convergence.py` | Regret and effective-sample-size plots over several environments (`convergence.pdf`/`.png`). Needs `numpy` and `matplotlib`. |
| `docs/report.tex` | Full technical report — derivations, design rationale, worked encoding example, empirical results. |

Every module has a `main()`, so each stage runs standalone:

```bash
python turing_machine.py          # two toy machines: alternating bits, single bit
python encoder.py                 # encode a machine to its bit string
python universal_turing_machine.py # round-trip encode -> decode -> run
python TMEnumerator.py            # sampler diagnostics: observed vs expected length distribution
python environments.py            # random vs optimal reward in each toy environment
python solomonoff_predictor.py    # learn the bandit from random actions, then predict a periodic sequence
python agent.py                   # the expectimax agent on the bandit and on ArmThenCollect
```

Requires Python 3.10+. Standard library only, except `convergence.py`, which plots with `numpy` and `matplotlib`.

## Design decisions

**One halt state, not accept/reject.** The textbook 7-tuple needs
`q_accept != q_reject`, which makes every 2-state machine halt after a single symbol —
computationally inert. Since 2-state machines have the shortest encodings and therefore
carry the most prior mass, that would render the most heavily weighted class of the
hypothesis space useless. Merging the halt states costs one `state_bits` field per
program and buys back the entire class.

**An explicit emit bit.** Each transition carries a flag for whether it emits. Output is
the stream of emitted symbols mod 2, so the output stays binary whatever the tape
alphabet size is, and a machine can compute silently before producing anything.

**Encoding layout.** `states (unary) | alphabet (unary) | start | halt | transitions | blank`.
The two unary headers are self-delimiting, which fixes `state_bits` and `symbol_bits`
for everything that follows, so the decoder never needs separators.

**Stratified sampling instead of enumeration.** Exhaustive enumeration over programs of
length `l` is `2^l` — hopeless past trivial bounds. `TMEnumerator` instead partitions the
space into `(n, k)` classes (n states, k symbols), computes each class's exact prior mass
as `|class| * 2^(l - encoding_length)` in Python big integers with no float conversion,
and samples classes proportionally before drawing a uniform machine within the chosen
class. `length_report()` cross-checks the sampled length distribution against the
analytic one.

**Live machines, advanced one bit per cycle.** Each candidate is a resumable
`TuringMachine`. On every observation each survivor runs `run_until_emit(t)` until it emits
its next bit, halts, or exceeds the per-cycle budget `t`. Nothing is precomputed, so there
is no cap on sequence length. An agent needs this, because its percepts depend on actions
that are chosen later. `restart()` rewinds the pool so one sampled prior can be replayed.

**Actions are written under the head.** At the start of each cycle the action's bits are
written into the tape cells starting under the head, then the machine runs until it has
emitted one percept (`TuringMachine.run_cycle`). The first step of every cycle therefore reads
the action, percepts cannot depend on future actions, and programs, encoding and prior are
unchanged. A machine that needs old actions must keep them in its state. Percepts are encoded
reward bits first, as Hutter writes `x_k = r_k o_k`. Under this scheme 4,096 of the 262,144
2x2 machines implement the bandit `r = a` (checked exhaustively in the tests).

**Queries run on clones, commits run on the real machines.** `predict(a)` asks every survivor
what it *would* emit after `a`, on a `clone()`, so the agent can ask about every action before
choosing without moving any real machine. `update(percept, a)` then advances the real
machines for the action actually played and drops those that disagree.

**Expectimax branches on what the survivors emit.** The value of a history with `m` cycles
left is the max over actions of the expected reward plus the discounted value of what
follows, the expectation taken under the mixture. Every program is deterministic, so a chance
node only branches on percepts some survivor actually emits, and each branch's child pool is
exactly the programs consistent with it. The tree therefore does its own filtering, on
clones, and the model is never touched while planning. Values are exact `Fraction`s, so ties
are real ties, broken at random. Planning is depth-first, so the clones alive at once are the
ones along the current path. On a pool larger than `plan_limit` draws, the agent plans on a
posterior sample of that size.

**A finite horizon needs a discount to break ties.** In `ArmThenCollect`, with an even horizon,
collecting now and waiting both fit `m/2` rewards in the window, and with an odd horizon the
same happens from the unarmed state. Undiscounted horizon-2 play therefore wastes cycles on
random tie-breaks (0.37 average instead of 0.5). Any discount below 1 makes earlier reward
worth slightly more and breaks those ties; `discount=1` is Hutter's undiscounted sum.

**`K(x)` is an analysis tool; the prior lives in the sampling counts.** Kolmogorov
complexity is incomputable, so nothing in the predictor calls `bounded_kolmogorov`. The
sampler already draws each program with probability `∝ 2^-|p|`, so a program's weight is
simply how many times it was drawn. Identical draws are merged into one machine with a
count. Weighting by `2^-|p|` again would count the prior twice.

## Results

All numbers below use a 2,000,000-draw prior with `l = 115` bits and `t = 100` steps per bit,
sampled with `random.Random(0)`.

**Sequence prediction.** On `0,1,0,1,...`, `P(next=1)` moves
`0.493, 0.096, 0.463, 0.737, 0.075, 0.980, 0.006, 0.998, 0.001, 1.0, 0.0, 1.0, ...`: correct
and confident (within 0.1 of the right bit) from the fifth observation on. The survivor pool falls from 554,886 draws after
the first bit to a stable 5,965, mass concentrating on the many weight-equivalent period-2
hypotheses, which is what the convergence argument predicts. The period-5 sequence
`1,0,0,0,1,...` takes longer: correct and confident from the eleventh observation on, with
13 surviving programs.

**Learning an environment from actions.** With random actions on `DeterministicBandit`
(`r = a`), the model's `ξ(r=1 | h, a=1)` reaches 0.95 after 5 cycles and 1.0 after 8, while
`ξ(r=1 | h, a=0)` falls to about 0.01. About 28,000 draws survive. Roughly 16,000 of them are expected to be the
2x2 machines that copy the action (1/64 of that class). On `ArmThenCollect` (`r = 1` only for a 0 played right after a 1) the
pool shrinks to 172 distinct programs in 20 cycles. By then it predicts the payoff after an arming 1
with probability 0.75 to 0.99, but it is still unsure what happens after two 0s in a row
(about 0.36 instead of 0). That case comes up rarely under random actions.

**The agent.** With expectimax choosing the actions (5% random exploration, discount 0.9):

- `DeterministicBandit`, 25-bit / 20,000-draw prior, horizon 1: average reward 0.975 over 200
  cycles, against 0.48 for random play. 0.975 is the ceiling with 5% exploration.
- `ArmThenCollect`, 60-bit / 200,000-draw prior, horizon 2: average reward 0.483 over 300
  cycles, against 0.247 for random play and 0.5 for optimal play. It settles into the optimal
  arm-collect alternation within about six cycles, with 22–56 programs surviving.

The whole run takes about 5 s and 260 MB.

Two failure modes, both structural rather than a matter of sample budget:

- **Sequences needing a counter.** A doubling-block sequence (runs of length
  1,1,2,2,4,4,8,8,...) empties the survivor pool after 11 observations and
  `predict_next` falls back to 0.5. Counting needs enough states and transitions to
  implement a counter, and those classes are exactly the ones the prior starves. The
  theory guarantees convergence only when the true program lies inside the sampled
  space.
- **Stochastic sources.** A biased coin cannot be modelled at all. Each candidate is a
  deterministic function of the actions it has been fed, so a single wrong percept
  eliminates it, and enough coin flips eliminate every hypothesis in turn. On `CoinFlip`
  a 300,000-draw pool is empty after 6 cycles. Two fixes: a second read-only random input
  tape, as in Hutter's formulation, so `M` becomes a weighted sum over program
  *behaviours* rather than a consistency filter over program *outputs*; or a small noise
  likelihood per program instead of hard elimination.

## Roadmap

- Stochastic environments: a random input tape or a noise likelihood per program
- ρUCT (Monte Carlo tree search) for longer horizons, checked against exact expectimax
- Learning curves against random and optimal play, on more environments

See `docs/report.tex` for the full derivations and the development retrospective.

## Licence

MIT.
