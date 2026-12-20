# Starting point: consistency filtering, and why precomputing outputs fails with actions

Ivan already understands that the predictor keeps a pool of programs and removes the ones whose output disagrees with what the environment produced. They also explained, unprompted, why "simulate every program up front" can't work for an agent: the program's output has to depend on action bits that don't exist yet. They proposed giving programs an extra tape holding the agent's bits, which is what Hutter's chronological Turing machines do (Hutter 2007, §2.1).

**Evidence:** their own explanation in session 1, before any lesson.

**Implications:** don't re-teach filtering or the live-machine motivation. The action-input design (write the action under the head vs. a separate input tape) can build directly on their "extra tape" idea in the stage 2 lesson.
