# Universal AI (AIXI) Resources

## Knowledge

- [Paper: J. Veness, K. S. Ng, M. Hutter, W. Uther, D. Silver, "A Monte-Carlo AIXI Approximation", JAIR 2011 (arXiv:0909.0801)](https://arxiv.org/abs/0909.0801)
  The clearest primary source for the agent setting and the practical approximation. §2 (pp. 3–5): history, environment as a conditional distribution over percepts given actions, value. §4: ρUCT planning. §5: Context Tree Weighting (CTW). §7: benchmark domains. Use for: notation, expectimax, ρUCT, toy environments.
- [Paper: M. Hutter, "Universal Algorithmic Intelligence: A mathematical top→down approach" (arXiv:cs/0701125)](https://arxiv.org/abs/cs/0701125)
  Hutter's own self-contained account of AIXI. §2.1 (pp. 6–7): the agent model and chronological Turing machines (separate input and output tapes for agent and environment). Later sections: AIXI equation, AIXItl. Use for: the definitive definitions and anything the report cites as "Hutter".
- [Book: M. Hutter, D. Quarel, E. Catt, _An Introduction to Universal Artificial Intelligence_ (2024)](http://www.hutter1.net/ai/uaibook2.htm)
  Textbook-level, newer than the papers, includes CTW and MC-AIXI-CTW chapters. Use for: theory depth once the papers' notation is familiar.
- In-repo: `docs/research/next-steps-expectimax.md`
  The roadmap for this project, with sources. Use for: what to build next and why.

## Wisdom (Communities)

- [Alignment Forum, AIXI tag](https://www.alignmentforum.org/tag/aixi)
  Long-running technical discussion of AIXI and its variants by researchers. Use for: theory questions and critique of design choices (priors, semimeasures, death).

## Gaps
- No active community found yet that focuses on *implementing* AIXI approximations. Candidates still to check: r/reinforcementlearning (couldn't be fetched this session), the authors of AIXIjs / pyaixi.
