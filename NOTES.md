# Teaching notes

## How Ivan wants to be taught (from their AGENTS.md and the first session)
- Direct. No praise, reassurance or pep talk. Lead with the answer.
- Before explaining, ask what they currently think; fix only the point where it's wrong.
- One idea per lesson, in dependency order. Don't move on until they can explain the current step back.
- Real maths, every symbol defined before use. Prose over tables for concepts.
- Analogies only from code, algorithms, DP, prefix sums, or this repo. No cartoon analogies.
- Give a case small enough to compute by hand; let them find the pattern.
- Keep one running example for the whole topic (see below). If it changes, say so.
- Prefer "implement it and test it" over more explanation. They write the code; give specs and failing inputs, not solutions.
- If they say "I don't understand", ask where exactly it stops making sense.
- Use they/them.

## Running example (keep fixed across lessons)
- Environment: the **bandit**, `DeterministicBandit`: $r_k = a_k$. Widths $l_A = 1$, $l_O = 0$, $l_R = 1$, so $l_X = 1$.
- Hypothesis pool (counts = sampler draws = prior weight), total 13:
  always-0 (4), always-1 (4), copy $r_k=a_k$ (2), flip $r_k = 1-a_k$ (2), echo $r_k = a_{k-1}$ with $a_0 = 0$ (1).
- Second environment for planning lessons later: `ArmThenCollect` ($r_k = a_{k-1} \wedge \lnot a_k$).

## Notation
- Follow Veness et al. 2011 §2: action $a_k$, percept $x_k = (o_k, r_k)$, history $h$, model $\xi$, true environment $\mu$.
- Hutter writes the action as $y_k$ and the percept as $x_k \equiv r_k o_k$ (reward first). Mention when citing Hutter.

## Working notes
- Ivan doesn't know CTW (Context Tree Weighting) yet. Introduce it when a cheap model class is needed (roadmap stage 5), not before.
- Stochastic environments are in scope for the final version.
- Session 3: lesson 0002 written (query vs commit, clone). Lesson 1's coding task (`environments.py`) not done yet. Lesson 3 is planned: how a TM reads $a$ (write under the head vs. a separate input tape; their "single shared tape" idea), and whether the encoder/prior change.
- Session 4: lesson 0003 written (option A: action under the head; B and C as ablations). Ivan asked to skip the lesson-2 explain-back and move on, and asked me to implement option A once lesson 3 is done (explicit request, overrides 'they write the code').
- Session 4: implemented option A (`feed`, `run_cycle`, `predict(action)`, `update(percept, action)`) and `environments.py` at Ivan's request. Lessons 2–3 sketched `update(a, x)`; the real signature is `update(percept, action="")` so the old `update(bit)` calls still work. Next lesson: planning (exact expectimax on `ArmThenCollect`).
- Verified by enumeration: in the 2×2 class under option A, copy 4096, flip 4096, always-0 12288, always-1 12288, echo 0 (of 262144). Lesson 1's counts are invented; noted in lesson 3.
- The teaching files live in the repo root (the skill's convention). Asked whether to gitignore them; no answer yet.
