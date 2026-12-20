# Next step: from the Solomonoff predictor to an expectimax agent

*Research note, 2026-12-16. Grounded in the repo state on branch `feat/keep-live-machines` (HEAD `267b493` plus uncommitted changes). Citations point to the primary sources listed under [Sources](#sources). Anything marked **(design)** or **(estimate)** is this note's own proposal or arithmetic. It is not taken from the literature.*

---

## TL;DR

1. **Finish the live-machine refactor first.** The working tree is half-migrated, and one test currently fails (details in §1). The next model has to work this way: once outputs depend on actions, they can't be precomputed. Every hypothesis must be a *resumable* machine that is advanced one cycle at a time. `run_until_emit` and the per-cycle $t$ bound are already the right primitives.
2. **Make the model action-conditional.** Write the agent's action onto the machine's tape at the start of each cycle. Then run the machine until it has emitted exactly $l_X = l_O + l_R$ percept bits. The consistency filter becomes "the emitted chunk equals the actual percept". The predictor becomes $\hat\xi(x \mid h\,a)$, the fraction of live survivors that emit $x$. Neither the encoder nor the prior changes.
3. **Planning: exact expectimax first, then ρUCT with root sampling.** Each sampled program is deterministic, so you can sample one surviving program at the root of every simulation and roll out only that machine. Guez et al. show that this is equivalent in distribution to updating the whole mixture at every node. So ρUCT never has to clone or revert the whole pool. It only clones one machine per simulation.
4. **Validate the planner with cheaper models before trusting the TM mixture.** Test it with the true environment as the model (AIμ). Then test it with a small hand-picked Bayes mixture, as AIXIjs does. Optionally add CTW later, as in MC-AIXI-CTW.
5. **Start with deterministic environments that tiny machines can realise.** The sampled prior only covers the $2{\times}2$ class densely. None of the standard MC-AIXI domains are deterministic, and all of them need bigger machines. Use a deterministic bandit and a one-bit-memory "arm-then-collect" environment. Move on to coin-flip, 1d-maze and biased RPS only once the model can handle noise.

---

## 1. What exists today (verified by reading and running the code)

| Component | State | Relevance to the agent |
|---|---|---|
| `TuringMachine.step/run/run_until_emit` (`turing_machine.py:26-96`) | Works. `run_until_emit(budget)` advances a machine until one bit is emitted, it halts, or it stalls | **Core primitive** for a resumable, cycle-by-cycle environment model |
| `TMEnumerator` (`TMEnumerator.py`) | Exact stratified sampler. A draw has probability $2^{-L_c}/Z$ | The prior, reusable unchanged |
| `SolomonoffPredictor` (`solomonoff_predictor.py`) | Simulates every program **once, up front** (`_simulate` → `utm.run_on_input("", ...)`). `update` and `predict_next` only index into the precomputed `output` lists | **Cannot be action-conditional as written**: the output must depend on actions chosen later |
| Weights | Since `eba4649` the prior is carried *only* by sampling frequency. `predict_next` counts survivors (`solomonoff_predictor.py:152-174`) | Simplifies planning: a uniform pick among survivors is a draw from the posterior |
| Uncommitted refactor | `_CandidateProgram.__init__(program, output, status)` now takes a `TuringMachine`. The call site (`solomonoff_predictor.py:98`) still passes the program *string* positionally, and the declared `string` slot is never set | **Broken.** `test_serial_and_parallel_pools_agree` fails with `AttributeError: ... no attribute 'string'` (ran it). The `verbose=True` path (`length_report([len(p.string) ...])`) would fail the same way |

Other problems that block or confuse the next step:

- `solomonoff_predictor.py:4-5` imports `matplotlib` and `numpy` but never uses them. That breaks the README's "standard library only" claim.
- `convergence.py` still reads `predictor.total_surviving_weight` and `p.weight` (`convergence.py:130,135,148`). Both were removed in `eba4649`, so the script is stale.
- `docs/report.tex` §"Implementation" still describes stored weights $2^{s-\ell}$, a `get_posterior` method, and outputs "produced once during initialisation". None of these match the code any more.
- `bounded_kolmogorov` crashes on its first candidate. `decode("")` prints "rejected" and returns `False` without setting `self.tm`, then `run_on_input` raises `AttributeError` (ran it). Later rejections would silently re-run the *previous* machine. This doesn't touch the agent path, because the enumerator only produces valid machines.
- **Terminology.** Hutter's **AIXItl** (Hutter 2007, §6.6) is a *proof-searching best-vote* algorithm. It picks among policies $p$ with a provable value claim $w_k^p$. What this repo builds is the time- and length-bounded mixture **AIξ$^{\tilde t\tilde l}$** (Hutter 2007, §6.1, eq. 42). There, $\xi^{\tilde t\tilde l}$ sums $2^{-\ell(\rho)}$ over environments of length $\le\tilde l$ and time $\le\tilde t$, and Hutter treats it as a step on the way to AIXItl. The MC-AIXI paper (§8) also describes AIXItl as "picks the best output (in the sense of maximising a provable lower bound for the true value)". Consider adjusting the README and report wording.

---

## 2. The gap: sequence predictor → action-conditional environment model

### 2.1 What the agent needs

An environment is a chronological conditional distribution over percepts $x_k=(o_k,r_k)$ given actions (Veness et al. 2011, Def. 2, eq. 2):

```latex
\rho_{n-1}(x_{<n}\mid a_{<n}) \;=\; \sum_{x_n\in\mathcal X}\rho_n(x_{1:n}\mid a_{1:n}),
\qquad
\rho(x_n\mid ax_{<n}a_n) \;=\; \frac{\rho(x_{1:n}\mid a_{1:n})}{\rho(x_{<n}\mid a_{<n})}.
```

For AIXI the model is Hutter's universal mixture over chronological programs $q$ (Hutter 2007, eq. 21):

```latex
\xi(yx_{1:k}) \;=\; \sum_{q\,:\,q(y_{1:k}) = x_{1:k}} 2^{-\ell(q)} .
```

Hutter's machines are *chronological Turing machines*. Each has a unidirectional input tape, a unidirectional output tape and a work tape. In cycle $k$ the agent writes $y_k$, the environment $q$ reads $y_k$ and writes $x_k\equiv r_k o_k$, and then the next cycle begins (Hutter 2007, §2.1). The chronological condition says a percept may not depend on *future* actions.

The current predictor is the special case $|\mathcal A|=1$, $l_X=1$. Its programs get no input at all: they run on an empty tape, `reset("")`.

### 2.2 How a program should read actions (design options)

The current TM has one work tape plus an append-only output list. Here are three ways to give it an input:

| Option | Mechanism | Encoder / prior change | Pros | Cons |
|---|---|---|---|---|
| **A. Write the action under the head** **(design, recommended first)** | At the start of cycle $k$, write the $l_A$ action bits as tape symbols at `head_pos, head_pos+1, ...`. Then resume the machine until it emits $l_X$ bits | **None.** `Encoder`, `TMEnumerator` and the exact class masses stay valid | Minimal change. The first transition of every cycle *necessarily* branches on the action, because `step` reads the cell under the head. Chronological by construction: $a_{k+1}$ isn't on the tape while $x_k$ is computed | Ad-hoc convention. It overwrites work-tape cells. A machine that needs past actions has to store them itself (in its state or elsewhere on the tape) |
| **B. Action-indexed transitions** | $\delta: Q\times\Gamma\times\mathcal A\to Q\times\Gamma\times\{L,R\}\times\{0,1\}$. The current action is visible on every step of the cycle | Table grows by a factor of $\lvert\mathcal A\rvert$. `_encoding_length` and `_class_size` need an extra factor | Clean "Mealy-style" semantics | Longer encodings push prior mass towards fewer states. Needs changes to `TuringMachine`, `Encoder`, `UniversalTuringMachine.decode` and `TMEnumerator` |
| **C. Hutter's input tape** | A second read-only tape with its own right-moving head, plus a "read" flag per transition | Larger table, new fields | Faithful to Hutter's chronological TM (Hutter 2007, §2.1). Can read arbitrarily old actions | The most work, and the biggest encodings for the same behaviour |

The report already says the emit bit is "a restricted instance of the standard equivalence between a single-tape and a multi-tape Turing machine". Option A extends the same idea to the input side. Start with A and keep B or C as a later ablation.

### 2.3 Percept encoding and chunked emission

- **Fixed bit widths per domain.** MC-AIXI uses a fixed number of bits for actions, observations and rewards in each domain (Veness et al. 2011, §7, Table 2). Rewards are unsigned integers, and negative rewards are shifted by a constant offset that is removed when reporting results. The reference C++ encodes **reward bits first, then observation bits** (`Agent::encodePercept` in `agent.cpp`). Pick one order and document it.
- **One percept = $l_X=l_O+l_R$ emitted bits.** The cycle loop for each live machine is: write $a_k$, then call `run_until_emit(t)` $l_X$ times. Possible outcomes:
  - all $l_X$ bits emitted → the percept chunk $\hat x_k$;
  - `halted` or `stalled` partway through → the machine has **no opinion** in this cycle. This is semimeasure loss.
- **Consistency filter.** A program survives cycle $k$ only if it produced a full chunk and $\hat x_k = x_k$.
- **Prediction.** The prior is carried by sampling multiplicity (`test_counts_are_the_weights`), so with $S_h$ the survivors after history $h$:

```latex
\hat\xi(x \mid h\,a) \;=\;
\frac{\#\{p\in S_h : p(h\,a)\text{ emits } x\}}{\#\{p\in S_h : p(h\,a)\text{ emits a full chunk}\}} .
```

  Leaving stalled programs out of both numerator and denominator is what `predict_next` already does. It turns the semimeasure into a measure. That is a modelling choice: Martin, Everitt & Hutter (2016) argue that the shortfall of a semimeasure can be read as the agent's estimated probability of *death*, and that agent behaviour then depends on shifts of the reward scale. Document whichever choice you make.
- **Why the pool can no longer be precomputed.** $x_k$ depends on $a_{1:k}$, which isn't known in advance. Every survivor has to be **advanced by one cycle per real time step**, so the pool must hold live `TuringMachine` objects. That is exactly what the branch name is about. Hutter's AIXItl does the same thing (Hutter 2007, §6.6, step 5): computation is "performed incrementally by adding $\dot y\dot x_{k-1}$ to the input tape and continuing the computation of the previous cycle". It also uses a *per-cycle* time bound $\tilde t$ (step 3), which matches commit `cfefe6f`.

### 2.4 Proposed model interface (design)

Mirror the shape of the reference implementations: MC-AIXI's `modelUpdate(action)`, `modelUpdate(percept)`, `genPerceptAndUpdate` and `modelRevert(ModelUndo)` in `agent.cpp`, and AIXIjs's `BayesMixture.perform/bayesUpdate/generatePercept/save/load` in `src/models/mixture.js`.

```python
class EnvironmentModel(Protocol):
    def update_action(self, a: int) -> None: ...        # feed a_k
    def update_percept(self, x: int) -> None: ...       # condition on x_k (filter / Bayes update)
    def predict(self, x: int) -> float: ...             # xi(x | h a); needed for exact expectimax and for logging loss
    def sample_percept(self, rng) -> int: ...           # draw x ~ xi(. | h a)
    def sample_hypothesis(self, rng) -> "Simulator": ...  # for root sampling (section 3.3)

class Simulator(Protocol):                               # one deterministic hypothesis, cloned
    def step(self, a: int) -> int | None: ...           # percept, or None if it stalled or halted
```

The existing `SolomonoffPredictor` then becomes the special case where actions are ignored ($l_A=0$, $l_X=1$). The current period-2 tests stay valid as regression tests.

### 2.5 Engineering consequences for the pool

- **Deduplicate with multiplicities.** With 2M samples at $L_{\max}=115$, about 52% of draws land in the $2{\times}2$ class (report, Table 1). That class has only $k\cdot n(n-1)\cdot(4nk)^{nk}=2\cdot2\cdot16^4=262{,}144$ distinct machines. So about $1.04\mathrm M$ draws collapse to at most 262k unique machines, roughly 4 copies each **(estimate)**. Store `(machine, count)` and keep using counts as weights. This cuts per-cycle work several-fold.
- **Cloning cost.** A hand-written clone (copy the scalars, `tape.copy()`, drop or replace `output`) ran at about $4\times10^5$/s. `copy.deepcopy` ran at about $3\times10^4$/s, 12× slower (measured on this machine with 2,000 sampled machines). Add an explicit `TuringMachine.clone()`. Since only the current chunk matters, the `output` list could become a counter plus the last chunk.
- **Per-real-cycle cost.** Roughly $N_{\text{unique}}\cdot l_X\cdot t$ steps. The measured raw speed was $\approx 4\times10^6$ `step()` calls/s. That is an upper bound, because halted machines return immediately. So with $N\approx 2.5\times10^5$, $l_X=1$, $t=100$, one real cycle takes up to a few seconds single-core. The existing `multiprocessing` code builds outputs in workers and then *returns* them. With live machines you need **persistent workers that each own a shard of the pool**. Each cycle you broadcast $(a_k, x_k)$ to them and gather survivor counts or percept histograms.

---

## 3. Planning

### 3.1 The exact objective

AIXI's action at time $t$ with horizon $m$ (Hutter 2007, eq. 22; restated as eq. 1 in Veness et al. 2011):

```latex
a_t^{*} \;=\; \arg\max_{a_t}\sum_{o_t r_t}\;\cdots\;\max_{a_{t+m}}\sum_{o_{t+m} r_{t+m}}
\big[r_t+\cdots+r_{t+m}\big]
\sum_{q\,:\,U(q,\,a_1\ldots a_{t+m}) \,=\, o_1 r_1\ldots o_{t+m} r_{t+m}} 2^{-\ell(q)} .
```

The same thing written recursively for any environment model $\rho$ (Veness et al. 2011, eqs. 6–7):

```latex
V^m_\rho(h) \;=\; \max_{a_{t+1}}\sum_{x_{t+1}}\rho(x_{t+1}\mid h a_{t+1})\cdots
\max_{a_{t+m}}\sum_{x_{t+m}}\rho(x_{t+m}\mid h\,ax_{t+1:t+m-1}a_{t+m})
\Big[\sum_{i=t+1}^{t+m} r_i\Big],
\qquad
a^*_{t+1} = \arg\max_{a_{t+1}} V^m_\rho(ax_{1:t}\,a_{t+1}).
```

**Why it is exponential.** Naive expectimax costs $O(\lvert\mathcal A\times\mathcal X\rvert^m)$ model evaluations (Veness et al. 2011, §4, first paragraph). With a time- and length-bounded mixture, Hutter puts the cost per cycle at $O(\lvert\mathcal Y\rvert^{h_k}\lvert\mathcal X\rvert^{h_k}\cdot 2^{\tilde l}\cdot\tilde t)$ (Hutter 2007, eq. 43). That is exponential in both the horizon and the program-length bound.

### 3.2 Exact expectimax over a *deterministic* sampled pool (milestone 3)

**(design)** Every hypothesis in the pool is deterministic, so you never need to enumerate unobserved percepts. You only branch on percepts that some survivor actually emits. Recursively split the pool by the chunk each machine emits:

```python
def expectimax(pool, depth):            # pool: list of (machine, count); machines are cloned per branch
    if depth == 0 or not pool:
        return 0.0
    best = -inf
    for a in actions:
        groups = defaultdict(list)      # percept -> sub-pool
        for m, c in pool:
            m2 = m.clone(); x = run_one_cycle(m2, a)   # write a, emit l_X bits
            if x is not None:
                groups[x].append((m2, c))
        live = sum(c for g in groups.values() for _, c in g)
        if live == 0:
            continue                    # every hypothesis is silent on this action (semimeasure loss)
        v = sum(sum(c for _, c in g) / live * (reward(x) + expectimax(g, depth - 1))
                for x, g in groups.items())
        best = max(best, v)
    return best
```

Each level partitions the pool, so the total work is $O(N\cdot\lvert\mathcal A\rvert^{m}\cdot l_X\cdot t)$ machine steps **(estimate)**. It is exponential in $m$ but **exact for $\hat\xi$**, which makes it the correctness oracle for ρUCT. Use it with $m\le 3$ and a pool that has already been filtered down.

### 3.3 ρUCT: MCTS over the mixture (milestone 4)

ρUCT (Veness et al. 2011, §4, Algorithms 1–4) is UCT (Kocsis & Szepesvári 2006) with *histories* in place of states:

- **Tree.** Decision nodes (history ending in a percept) alternate with chance nodes (history ending in an action). Each node stores a visit count $T(\cdot)$ and a mean return $\hat V(\cdot)$.
- **Selection at decision nodes.** UCB, with the return normalised by the horizon and the reward range $[\alpha,\beta]$ (eq. 14). Untried actions get value $\infty$.

```latex
a_{\text{UCB}}(h) = \arg\max_{a\in\mathcal A}
\begin{cases}
\dfrac{1}{m(\beta-\alpha)}\hat V(ha) + C\sqrt{\dfrac{\log T(h)}{T(ha)}} & T(ha)>0\\[4pt]
\infty & \text{otherwise}
\end{cases}
```

- **Chance nodes.** *Sample one percept* $x\sim\rho(\cdot\mid ha)$ and create the child if it is new (Algorithm 2, line 4). A **sampler** is required, not just a predictor.
- **Leaves.** Use a random rollout policy until the horizon (Algorithm 4).
- **Backup.** Running mean (eqs. 15–16). Optionally keep the subtree under the real $(a,o,r)$ for the next step (§4, "Pseudocode").
- **Model update and revert.** In MC-AIXI the model is *conditioned* on each simulated percept along the path and must be **restored after every simulation**. `Agent::search` builds a `ModelUndo`, then calls `sample` and `modelRevert(undo)` in a loop. Copying CTW trees was rejected as too slow. They revert by replaying the history backwards in $O(Dm\log\lvert\mathcal O\rvert\lvert\mathcal R\rvert)$ (§6, "Efficient Combination of FAC-CTW with ρUCT"). AIXIjs does the same with `model.save()` before planning and `model.load()` after each simulation (`src/planners/mcts.js`). ρUCT is consistent: it converges to expectimax, the same guarantee Kocsis & Szepesvári give for UCT (eq. 17).

**What this implies for the TM pool, and the key trick: root sampling.** Filtering and reverting the whole pool at every simulated step would cost $O(N\cdot m\cdot l_X t)$ per simulation, which is hopeless. Because $\hat\xi$ is a mixture of *deterministic* programs, do this instead. At the start of each simulation, **draw one survivor $p$ uniformly** (with multiplicity, which is a draw from the posterior), clone it, and generate every percept of that simulation by running $p$ on the actions chosen along the path. This is the *root sampling* of POMCP (Silver & Veness 2010) and BAMCP (Guez, Silver & Dayan 2012, §3.1). Their Lemma 1 shows that the distribution of samples reaching each tree node equals the one you would get by explicitly updating the belief, so the search tree acts as the filter. In this setting **(design)**:

- cost per simulation is $O(m\cdot l_X\cdot t)$ plus one clone, independent of $N$;
- the pool never changes during search, so no save or revert is needed;
- AIXIjs's `BayesMixture.generatePercept` (sample $\nu\sim w$, then let $\nu$ generate) is the per-step version of the same idea.

**Gotcha: stalls in mid-simulation.** If $p$ stalls on some simulated action, you must pick a semantics. Option 1: end the rollout with zero further reward ("death", per Martin et al. 2016). Option 2: discard the simulation and draw again. Option 2 approximates the normalised $\hat\xi$ but is biased, because stalling depends on the actions. Make it a flag and test both against §3.2.

**Real-step loop** (MC-AIXI §6, "Top-level Algorithm"): run ρUCT, then choose an action with ε-greedy exploration, decaying as $\gamma^t\epsilon$ (Table 3). Send it to the environment, receive $(o,r)$, then advance and filter the *whole* pool once with `update_action` and `update_percept`.

### 3.4 Budget sanity check (estimate)

With $m=4$, $l_X=1$, $t=100$ and 1,000 simulations, one decision costs at most about $4\times10^5$ steps. At the measured raw speed that is about 0.1–1 s in pure Python. The real bottleneck is the per-cycle update of the whole pool (§2.5), not the planner.

---

## 4. Keep the TM mixture, but don't only use the TM mixture

**The problem is coverage, not just speed.** Expected copies of a *specific* machine in a sample of $N$ draws is $N\cdot\text{share}_c/\lvert c\rvert$ **(estimate, using report Table 1 shares and `_class_size`)**:

| Class | $\lvert c\rvert$ | Prior share | Expected copies per specific machine (2M draws) |
|---|---|---|---|
| $2\times2$ | 262,144 | 0.521 | ≈ 4 (class is effectively enumerated) |
| $3\times2$ | $2.29\times10^{9}$ | 0.0348 | ≈ $3\times10^{-5}$ |
| $2\times3$ | $1.15\times10^{9}$ | 0.0348 | ≈ $6\times10^{-5}$ |

An environment is only learnable if it is implemented by a $2{\times}2$ machine, or by a $3{\times}2$ or $2{\times}3$ machine with very many functionally equivalent variants (see §5.2). This is the same failure mode the README reports for the doubling-blocks sequence. The standard MC-AIXI domains need far more state than that.

**Recommendation: build the agent against the `EnvironmentModel` interface and implement three models.**

1. **The true environment as the model (AIμ).** If ρUCT with $\rho=\mu$ doesn't find the optimal policy, the bug is in the planner. This separates planner bugs from learning bugs.
2. **A small hand-picked Bayes mixture** (AIXIjs style). $\xi(e)=\sum_\nu w_\nu\,\nu(e\mid\cdot)$ with posterior updates $w_\nu\leftarrow w_\nu\,\nu(e)/\xi(e)$ (`mixture.js`: `xi`, `bayesUpdate`). Aslanides et al.'s $\mathcal M_{\text{loc}}$, for example, enumerates goal or dispenser locations, giving $\lvert\mathcal M\rvert=N^2$ for an $N\times N$ grid with $O(\lvert\mathcal M\rvert)$ updates (Aslanides et al. 2017, §3.2). It handles stochastic environments exactly and costs about 50 lines.
3. **The TM mixture**, the actual research object.
4. *(Optional, later.)* **CTW / FAC-CTW**, the MC-AIXI model class. It is a mixture over prediction suffix trees with $O(D\log\lvert\mathcal O\rvert\lvert\mathcal R\rvert)$ per-percept update cost and supports revert (Veness et al. 2011, §5–6). `pyaixi` is a pure-Python port you can compare against (`pyaixi/prediction/ctw_context_tree.py`). The Hutter, Quarel & Catt 2024 textbook covers CTW (ch. 4–5) and MC-AIXI-CTW (ch. 12).

Note on priors: Leike & Hutter (2015) show that AIXI has **no invariance theorem**. An unlucky UTM or encoding can make the agent misbehave arbitrarily. The report's appeal to the invariance theorem (§3.2) covers $K$ and prediction, but it doesn't carry over to agent behaviour. That is another reason to report results across several model classes.

**Stochastic environments.** The hard consistency filter wipes out a pool of deterministic programs on any noisy percept stream (README, "Stochastic sources"). Hutter's mixture over deterministic programs is formally equivalent to a mixture over chronological semimeasures (Veness et al. 2011, eq. 11). With a *finite sampled* pool you still need likelihoods rather than 0/1 filtering. Two options:

- **(design, cheap)** Give each program an ε-noise channel: $\rho_p(x\mid h a)=1-\varepsilon$ if $p$ emits $x$, and $\varepsilon/(\lvert\mathcal X\rvert-1)$ otherwise. Weights become $\text{count}\times\prod\rho_p$. This is still a Bayes mixture in the sense of Veness et al. Def. 4 and Theorem 1, and it stops the pool from collapsing.
- The README's random-tape option: programs read coin flips. It is equivalent in the limit, but each (program, seed) pair is again a deterministic particle, so it needs resampling.

---

## 5. Toy environments

### 5.1 Literature domains (exact specs)

From Veness et al. 2011, §7 and Tables 1–2. "A/O/R bits" is the binary channel used there. Rewards are offset to be non-negative.

| Domain | $\lvert\mathcal A\rvert$ | $\lvert\mathcal O\rvert$ | A/O/R bits | Dynamics (paper text) | Deterministic? |
|---|---|---|---|---|---|
| 1d-maze | 2 | 1 | 1 / 1 / 1 | $1\times4$ corridor, left/right. Reward 1 on reaching the 3rd cell from the left, else 0. Random non-goal start. Observation constant. The reference `maze.cpp` teleports to a random `*` cell after entering the `!` cell | No (random start/teleport) |
| Cheese Maze | 4 | 16 | 2 / 4 / 5 | McCallum's maze. Observation = 4 wall bits. −10 for hitting a wall, +10 for the cheese, −1 per move | No |
| Tiger | 3 | 3 | 2 / 2 / 7 | listen/open-left/open-right. Tiger −100, gold +10, listen −1, hearing is correct with prob. 0.85 | No |
| Extended Tiger | 4 | 3 | 2 / 3 / 8 | Adds sit/stand. Must stand to open a door, can only listen while seated. Gold +30 | No |
| 4×4 Grid | 4 | 1 | 2 / 1 / 1 | Reward 1 on entering the bottom-right cell, then teleport to a random other cell. Uninformative observation | No |
| TicTacToe | 9 | 19683 | 4 / 18 / 3 | Random opponent. Win +2, draw +1, loss −2, illegal move −3 | No |
| Biased RPS | 3 | 3 | 2 / 2 / 2 | If the opponent won with rock last round it plays rock, otherwise uniform. Observation = opponent's last move. +1/0/−1 | No |
| Kuhn Poker | 2 | 6 | 1 / 4 / 3 | Agent acts second against a Nash opponent. Optimal mean reward $1/18$ per round | No |
| PO-Pacman | 4 | $2^{16}$ | 2 / 16 / 8 | $17\times17$ maze, 4 ghosts, 16-bit local observation | No |

Also see:

- **Coin flip** (pyaixi `coin_flip.py` and MC-AIXI C++ `coinflip.cpp`): 1 action, observation and reward bit each. Reward 1 for predicting the biased coin correctly. $p=0.7$ by default, and `conf/coin_flip.conf` uses $0.8$.
- **AIXIjs gridworld** (Aslanides et al. 2017, §3.1): $N\times N$ grid, actions $\{\leftarrow,\rightarrow,\uparrow,\downarrow,\varnothing\}$, observation = 4 wall bits. −1 for walking on an empty tile, −10 for bumping into a wall, +100 with probability $\theta$ on a dispenser tile. Starts at $(0,0)$, non-episodic. Model classes are $\mathcal M_{\text{loc}}$ ($N^2$ dispenser locations) or a factorised Dirichlet model.

**All of these are stochastic.** None of them can run under the current hard filter.

### 5.2 Recommended first environments for the TM agent (design)

Keep $l_O=0$: every extra emitted bit needs more machine. Use 1 action bit and 1 reward bit, so $l_X=1$ and both the action and the percept are a single bit.

1. **`DeterministicBandit`**: $r_k=a_k$. Optimal policy: always play 1. Horizon 1 is enough.
   - *Realised in the $2{\times}2$ class under option A:* working state $q_0$ with $\delta(q_0,s)=(q_0,s,\cdot,\text{emit})$, and $q_1=$ halt. It reads the action under the head, writes it back and emits it.
   - Equivalent variants: directions free ($2^2$) × halt rows free ($16^2$) × blank free (2) × labelling (2) = 4,096 of the 262,144 machines, i.e. $1/64$ of the class. Expect about $1.6\times10^4$ copies in 2M draws **(estimate)**.
   - Tests that action-conditioning, filtering and argmax work end to end.
2. **`ArmThenCollect`**: hidden bit $s_k=a_{k-1}$ (with $s_1=0$), and $r_k = s_k\wedge\neg a_k$. Pressing 1 "arms" and pressing 0 after that "collects". Optimal play alternates $1,0,1,0,\ldots$ for an average reward of $1/2$.
   - A horizon-1 planner is indifferent after a 0, since both actions give reward 0 immediately, so it **needs $m\ge2$**. That makes it the first real expectimax test.
   - *Realised in the $3{\times}2$ class under option A:* states $q_{\text{prev}=0}$ (start), $q_{\text{prev}=1}$ and halt. Each working transition emits, writing the reward bit as the symbol. Counting free directions ($2^4$), halt rows ($24^2$), blank (2) and labellings ($3!$) gives about $1.1\times10^5$ equivalent machines out of $2.29\times10^9$. Expect about 3 copies in 2M draws **(estimate)**. That is borderline, so **measure it** (milestone 2 test) or raise the sample count.
3. **Once the ε-noise likelihood (§4) exists:** coin flip (1/1/1 bits). Then the 1d-maze (1/1/1). For TM tractability, start with a variant where the observation width is 0 bits and the reset is deterministic. Then the original random-start version, and biased RPS (2/2/2). Run all of these with the hand-picked mixture and the true model too, for comparison.

---

## 6. Roadmap: small, testable milestones

| # | Milestone | Concrete work in this repo | Acceptance test |
|---|---|---|---|
| **0** | Finish and commit `feat/keep-live-machines` | Make `_CandidateProgram` hold a decoded `TuringMachine` (plus the string and a count). Build the pool with `utm.decode` or the enumerator directly. Rewrite `update` and `predict_next` to advance live machines with `run_until_emit(t)` instead of indexing precomputed lists. Add `TuringMachine.clone()`. Remove the unused `numpy`/`matplotlib` imports. Fix `test_serial_and_parallel_pools_agree`. Update `convergence.py` and the report's §Implementation | The existing `test_predictor.py` passes, including period-2 lock-on. A new test checks that live-machine predictions equal the old precomputed predictions on the same seed |
| **1** | Agent–environment interface and percept codec | `environments.py`: `Environment.step(a) -> (o, r)` with `action_bits/obs_bits/reward_bits`, a reward offset and an encode/decode codec (pick reward-first or obs-first and document it). Implement `DeterministicBandit`, `ArmThenCollect` and `CoinFlip(p)`. Add `run_episode(agent, env, cycles)` | Codec round-trip tests. Random-agent average reward matches the analytic value (bandit 0.5, coin flip 0.5) |
| **2** | Action-conditional TM model | `ActionConditionalMixture` with option A (write the action under the head, emit $l_X$ bits, per-cycle budget). Pool deduplicated with counts. `update_action`, `update_percept`, `predict`, `sample_hypothesis` | (a) With a hand-built pool, `predict` equals hand-computed fractions (like `test_counts_are_the_weights`). (b) **Realisability test:** exhaustively enumerate the $2\times2$ class (262k machines) and assert that some machine reproduces `DeterministicBandit` on random action sequences. Estimate the same for `ArmThenCollect` in $3\times2$. (c) After about 10 cycles of random actions on the bandit, $\hat\xi(r{=}1\mid h,a{=}1)\to1$ |
| **3** | Brute-force expectimax (§3.2) | `expectimax(model, m)` splitting the pool by percept. Also an AIμ version that runs it against the true environment model | AIμ: optimal action on both deterministic envs for $m\in\{1,2,3\}$. `ArmThenCollect` with $m=1$ shows the tie and $m=2$ picks "arm". The TM agent reaches about 1.0 average reward on the bandit and about 0.5 on ArmThenCollect after learning |
| **4** | ρUCT with root sampling (§3.3) | `rho_uct.py`: decision and chance nodes, UCB (eq. 14), random rollouts, running-mean backup, optional subtree reuse. `sample_hypothesis()` + `clone()` per simulation. Stall semantics as a flag | **ρUCT matches exact expectimax:** same root action and $\lvert\hat V-V\rvert<\epsilon$ as the simulation count grows, on the AIμ model and the TM model for $m\le3$. Seeded and reproducible |
| **5** | Cheaper model classes for validation | `BayesMixture` over a hand-picked list of `Environment`s (AIXIjs style, with `predict`, `sample_percept`, `save`/`load`). Then the ε-noise likelihood on the TM pool | Planner and agent results agree across the TM model, the hand-picked mixture and AIμ on the deterministic envs. Coin flip: the agent learns to always predict the biased side (average reward → $p$) |
| **6** | Evaluation | MC-AIXI protocol: a learning phase with ε-greedy exploration ($\gamma^t\epsilon$), then evaluation with no exploration over a fixed window, reporting average reward per cycle (Veness et al. 2011, §7). Baselines: random, optimal (AIμ with a large $m$), and optionally tabular Q-learning. Plot average reward and pool size and ESS over cycles (reuse the `convergence.py` layout) | One plot per environment. The TM agent approaches the optimal average reward on deterministic envs and beats random |
| **7** *(stretch)* | Scale-up | Persistent multiprocessing shards for the pool. Option B or C input semantics as an ablation. FAC-CTW model. Biased RPS, 1d-maze, Tiger | Same reward-per-cycle protocol against the published MC-AIXI numbers (Veness et al. 2011, Fig. 7 and Tables 5–6) |

---

## Sources

**Primary: theory**

- M. Hutter, *Universal Algorithmic Intelligence: A mathematical top→down approach*, IDSIA-01-03 / AGI 2007. arXiv:cs/0701125. https://arxiv.org/abs/cs/0701125
  - §2.1: chronological Turing machines.
  - eqs. 20–22: AIξ / AIXI.
  - §6.1, eqs. 42–43: the time- and length-bounded mixture $\xi^{\tilde t\tilde l}$ and its cost.
  - §6.6: the AIXItl algorithm, with an incremental per-cycle time bound.
- M. Hutter, *A Theory of Universal Artificial Intelligence based on Algorithmic Complexity*, 2000. arXiv:cs/0004001. https://arxiv.org/abs/cs/0004001
- M. Hutter, *Universal Artificial Intelligence: Sequential Decisions based on Algorithmic Probability*, Springer 2005 (book page). https://www.hutter1.net/ai/uaibook.htm
- M. Hutter, D. Quarel, E. Catt, *An Introduction to Universal Artificial Intelligence*, Chapman & Hall/CRC 2024 (book page; ch. 4–5 CTW, ch. 12 MC-AIXI-CTW, ch. 13 computational aspects). http://www.hutter1.net/ai/uaibook2.htm
- J. Leike, M. Hutter, *Bad Universal Priors and Notions of Optimality*, COLT 2015. arXiv:1510.04931. https://arxiv.org/abs/1510.04931
- J. Martin, T. Everitt, M. Hutter, *Death and Suicide in Universal Artificial Intelligence*, AGI 2016. arXiv:1606.00652. https://arxiv.org/abs/1606.00652
- J. Leike, *Nonparametric General Reinforcement Learning*, PhD thesis, ANU 2016. arXiv:1611.08944. https://arxiv.org/abs/1611.08944

**Primary: approximations and planning**

- J. Veness, K. S. Ng, M. Hutter, W. Uther, D. Silver, *A Monte-Carlo AIXI Approximation*, JAIR 40:95–142, 2011.
  - JAIR: https://www.jair.org/index.php/jair/article/view/10685
  - arXiv:0909.0801: https://arxiv.org/abs/0909.0801
  - Def. 2–4 and eqs. 2–11: environments, mixtures, expectimax.
  - §4, Algorithms 1–4 and eq. 14: ρUCT.
  - §6: model revert, top-level loop.
  - §7, Tables 1–3: domains and bit encodings.
- L. Kocsis, C. Szepesvári, *Bandit Based Monte-Carlo Planning*, ECML 2006. https://link.springer.com/chapter/10.1007/11871842_29
- D. Silver, J. Veness, *Monte-Carlo Planning in Large POMDPs* (POMCP, root sampling), NeurIPS 2010. https://papers.nips.cc/paper/2010/hash/edfbe1afcf9246bb0d40eb4d8027d90f-Abstract.html
- A. Guez, D. Silver, P. Dayan, *Efficient Bayes-Adaptive Reinforcement Learning using Sample-Based Search* (BAMCP; root sampling §3.1, Lemma 1), NeurIPS 2012. arXiv:1205.3109. https://arxiv.org/abs/1205.3109
- J. Aslanides, J. Leike, M. Hutter, *Universal Reinforcement Learning Algorithms: Survey and Experiments*, IJCAI 2017 (§3.1 gridworld, §3.2 model classes, ρUCT cost $O(\kappa m\lvert\mathcal M\rvert\lvert\mathcal A\rvert)$). arXiv:1705.10557. https://arxiv.org/abs/1705.10557
- S. Yang-Zhao, T. Wang, K. S. Ng, *A Direct Approximation of AIXI Using Logical State Abstractions*, NeurIPS 2022. arXiv:2210.06917. https://arxiv.org/abs/2210.06917
- J. Grau-Moya et al., *Learning Universal Predictors* (training predictors on UTM-generated data), 2024. arXiv:2401.14953. https://arxiv.org/abs/2401.14953

**Source code consulted**

- AIXIjs (Aslanides): https://github.com/aslanides/aixijs
  - `src/models/mixture.js`: `xi`, `bayesUpdate`, `generatePercept`, `save`, `load`.
  - `src/planners/mcts.js`: ρUCT with `model.save()` and `model.load()` around each simulation.
- MC-AIXI-CTW C++ reference (Veness et al., originally http://www.hutter1.net/publ/aixictwxcode.zip). Mirror consulted: https://github.com/moridinamael/mc-aixi
  - `src/agent.cpp`: `modelUpdate`, `modelRevert`, `ModelUndo`, `search`, `playout`, `encodePercept` (reward bits then observation bits).
  - `src/maze.cpp`, `conf/maze-4x4.conf`: maze, teleport and uninformative-observation semantics.
- pyaixi (pure-Python MC-AIXI-CTW port): https://github.com/gkassel/pyaixi
  - `pyaixi/environments/coin_flip.py`: 1/1/1 bits, $p=0.7$ default.
  - `pyaixi/agent.py`, `pyaixi/environment.py`: agent and environment interface.
