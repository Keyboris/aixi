# Mission: Universal AI (AIXI), from the Turing machine up

## Why
A personal project to learn AI properly by building a working approximation of Hutter's AIXI in this repo, from the Turing machine upwards. The more theory the better. The long-term hope is to turn the work into a paper; for now `docs/report.tex` is the write-up.

## Success looks like
- The agent runs on a real toy task and behaves intelligently: it learns the environment's patterns, predicts it autonomously, and acts to collect reward (measurably better than a random agent).
- Each piece (the action-conditional mixture, expectimax, ρUCT) can be derived and explained in `docs/report.tex`, including where the implementation departs from Hutter's AIXI.
- The final version handles stochastic environments, not only deterministic ones.

## Constraints
- Pure Python, standard library only (except plotting).
- Ivan writes the code himself while learning; lessons give specs and tests, not implementations.
- Personal project, no deadline.

## Out of scope
- None stated yet.
