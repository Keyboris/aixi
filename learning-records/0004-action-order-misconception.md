# Misconception: the action reaches the program only after the vote

Asked when $a_k$ reaches a candidate program, Ivan answered "after the distribution was computed and the vote was cast", because the agent has to evaluate all actions before choosing. The part they had right: the agent evaluates every action before committing. The error: each of those evaluations is itself a query in which the program reads $a$ *before* emitting $x_k$ (Hutter 2007, §2.1: "q reads $y_k$, q writes $x_k$"). They also pictured the action input as one tape shared by all programs, couldn't yet say what goes wrong with the `pending` cache when two actions are queried, and asked what "the prior" means here.

**Implications:** lesson 0002 teaches the order within a cycle and the hypothetical-query vs. real-commit distinction, using `next_bit`/`pending`/`clone` in the current code. The mechanism (how a machine reads $a$) and whether the encoding or prior change are lesson 0003.
