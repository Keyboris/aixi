---
Status: superseded by LR-0003
---

# Gap: what a percept is and what the model outputs

In session 1 Ivan said the percept is "all that has happened already" (that is the history), described the predictor's output as "a bit that represents the guess about the next action of the environment", and their account of the loop had no reward in it. They also called the predictor "the UTM"; the UTM only runs one program, the model is the mixture over the pool.

**Implications:** lesson 0001 teaches the interface: one percept $x_k = (o_k, r_k)$ per cycle, of fixed width $l_X$; the history $h$ is the sequence of past actions and percepts; the model outputs a probability $\xi(x_k \mid h, a_k)$ for each possible percept, and it needs $a_k$. Check with the lesson's exercises before moving on to stage 2. Supersede this record once they can state it back.
