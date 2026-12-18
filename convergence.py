"""Convergence diagnostics for the Monte Carlo Solomonoff predictor.

Samples the prior once (the expensive part), then rewinds it with
`predictor.restart()` and replays it against several environments and plots

  (top)    cumulative regret   = sum_t -log2 M(x_t | x_<t)  -  t * H(mu)
  (bottom) effective sample size of the surviving posterior

The top panel is the convergence claim: for a computable environment the
curve must flatten to a horizontal asymptote bounded by ~K(mu) bits.  The
bottom panel is the honest caveat: a flat loss curve sitting on an ESS of 1
is not convergence, it is a posterior that has collapsed onto one program.

Run from the directory containing solomonoff_predictor.py:

    python convergence.py
"""

from __future__ import annotations

import math
import random

import matplotlib
matplotlib.use("Agg")           # drop this line if you want an interactive window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from solomonoff_predictor import SolomonoffPredictor

# --------------------------------------------------------------------- config

PRIOR = dict(
    max_program_length=115,
    max_number_of_steps=100,
    samples=2_000_000,
)

HORIZON = 48          # bits predicted per run
SEEDS = 20            # independent runs per *stochastic* environment
LOSS_FLOOR = 1e-3     # probability floor, ~10 bits max penalty on one bit
OUT_STEM = "convergence"

plt.rcParams.update({
    "figure.constrained_layout.use": True,
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "legend.frameon": False,
})

# ---------------------------------------------------------------- environments


class Environment:
    """A bit source. `entropy_rate` is H(mu) in bits, used to form regret."""

    name = "environment"
    entropy_rate = 0.0
    stochastic = False

    def reset(self, seed: int) -> None:
        pass

    def next_bit(self) -> int:
        raise NotImplementedError


class Periodic(Environment):
    """Deterministic, low Kolmogorov complexity: the convergence case."""

    stochastic = False
    entropy_rate = 0.0

    def __init__(self, pattern):
        self.pattern = list(pattern)
        self.t = 0
        self.name = f"periodic {''.join(map(str, pattern))}"

    def reset(self, seed: int) -> None:
        self.t = 0

    def next_bit(self) -> int:
        bit = self.pattern[self.t % len(self.pattern)]
        self.t += 1
        return bit


class Bernoulli(Environment):
    """i.i.d. coin: no finite program reproduces it, so the posterior dies."""

    stochastic = True

    def __init__(self, p: float):
        self.p = p
        self.rng = random.Random()
        self.name = f"Bernoulli({p:g})"
        q = min(max(p, 1e-12), 1 - 1e-12)
        self.entropy_rate = -(q * math.log2(q) + (1 - q) * math.log2(1 - q))

    def reset(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def next_bit(self) -> int:
        return 1 if self.rng.random() <= self.p else 0


# -------------------------------------------------------------- measurements


def diversity(predictor: SolomonoffPredictor) -> tuple[float, int]:
    """Effective sample size of the current posterior, and raw survivor count.

    The prior lives in the sampling counts, so a program's posterior weight is
    its draw count. ESS = (sum_i c_i)^2 / sum_i c_i^2: n when n survivors were
    drawn equally often, 1 when a single program holds all the mass.
    """
    counts = np.fromiter((p.count for p in predictor.candidate_programs),
                         dtype=float, count=len(predictor.candidate_programs))
    if counts.size == 0:
        return 0.0, 0
    return float(counts.sum() ** 2 / np.square(counts).sum()), int(counts.sum())


def shortest_consistent(predictor: SolomonoffPredictor) -> float | None:
    """|p| of the shortest surviving program: an upper bound proxy for K(mu)."""
    if not predictor.candidate_programs:
        return None
    return float(min(len(p.string) for p in predictor.candidate_programs))


def run_once(predictor, env, horizon=HORIZON, seed=0, floor=LOSS_FLOOR):
    """One sweep. Returns per-step arrays plus the end-of-run description length."""
    predictor.restart()
    env.reset(seed)

    loss = np.empty(horizon)
    ess = np.empty(horizon)
    survivors = np.empty(horizon, dtype=int)
    p_next = np.empty(horizon)

    for t in range(horizon):
        p1 = predictor.predict_next()
        ess[t], survivors[t] = diversity(predictor)
        p_next[t] = p1

        bit = env.next_bit()
        p_obs = p1 if bit == 1 else 1.0 - p1
        # Floor only from below.  Clipping the top too would charge a perfect
        # prediction ~0.0014 bits/step and tilt the converged curve upwards.
        loss[t] = -math.log2(max(p_obs, floor))
        predictor.update(bit)

    return dict(
        loss=loss,
        cumulative=np.cumsum(loss),
        ess=ess,
        survivors=survivors,
        p_next=p_next,
        description_length=shortest_consistent(predictor),
    )


def run_environment(predictor, env, horizon=HORIZON, seeds=SEEDS):
    """Deterministic environments need one run; stochastic ones need a band."""
    n = seeds if env.stochastic else 1
    runs = [run_once(predictor, env, horizon, seed) for seed in range(n)]
    t = np.arange(1, horizon + 1)

    cumulative = np.stack([r["cumulative"] for r in runs])
    regret = cumulative - env.entropy_rate * t          # broadcast over rows
    ess = np.stack([r["ess"] for r in runs])
    lengths = [r["description_length"] for r in runs if r["description_length"]]

    return dict(
        env=env,
        t=t,
        regret=regret,
        ess=ess,
        n_runs=n,
        description_length=min(lengths) if lengths else None,
    )


def band(series: np.ndarray):
    """Median and interquartile range down the seed axis.

    Median/IQR rather than mean +/- std: Monte Carlo error here is heavy-tailed
    and mean-std goes negative on a log axis.
    """
    return (np.median(series, axis=0),
            np.percentile(series, 25, axis=0),
            np.percentile(series, 75, axis=0))


# -------------------------------------------------------------------- plotting


def plot(results, stem=OUT_STEM):
    fig, (ax_loss, ax_ess) = plt.subplots(
        2, 1, sharex=True, figsize=(6.0, 5.0),
        gridspec_kw={"height_ratios": [2, 1]},
    )

    seen_dl = False
    for i, res in enumerate(results):
        colour = f"C{i}"
        t, n = res["t"], res["n_runs"]
        label = res["env"].name + ("" if n == 1 else f" (median of {n})")

        med, lo, hi = band(res["regret"])
        ax_loss.plot(t, med, color=colour, lw=1.3, label=label)
        if n > 1:
            ax_loss.fill_between(t, lo, hi, color=colour, alpha=0.18, lw=0)

        med, lo, hi = band(res["ess"])
        ax_ess.plot(t, np.maximum(med, 1e-2), color=colour, lw=1.3)
        if n > 1:
            ax_ess.fill_between(t, np.maximum(lo, 1e-2), np.maximum(hi, 1e-2),
                                color=colour, alpha=0.18, lw=0)

        # A dead posterior predicts 0.5 forever: 1 bit/step, so regret climbs
        # at (1 - H(mu)) bits/step.  Anything approaching this slope has
        # stopped learning.
        ax_loss.plot(t, (1.0 - res["env"].entropy_rate) * t,
                     ls=":", color=colour, lw=0.9, alpha=0.6)

        if res["description_length"] is not None:
            ax_loss.axhline(res["description_length"], color=colour,
                            ls="--", lw=0.9, alpha=0.7)
            seen_dl = True

    ax_loss.set_ylabel("cumulative regret (bits)")
    ax_loss.set_title("Solomonoff predictor: regret and posterior diversity",
                      fontsize=10, loc="left")
    # Reference lines get grey proxy entries so the environments stay together
    # at the top of the legend.
    handles, labels = ax_loss.get_legend_handles_labels()
    handles.append(Line2D([], [], ls=":", color="0.4", lw=0.9))
    labels.append("dead posterior (predicts 0.5)")
    if seen_dl:
        handles.append(Line2D([], [], ls="--", color="0.4", lw=0.9))
        labels.append(r"shortest survivor $|p|$")
    ax_loss.set_ylim(top=ax_loss.get_ylim()[1] * 1.5)
    ax_loss.legend(handles, labels, loc="upper left", fontsize=8, ncols=2)
    ax_ess.set_yscale("log")
    ax_ess.set_ylabel(r"ESS $=1/\sum_i w_i^2$")
    ax_ess.set_xlabel(r"sequence length $t$")
    ax_ess.axhline(1.0, color="0.4", ls=":", lw=1.0)

    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=200)
    plt.close(fig)
    print(f"wrote {stem}.pdf and {stem}.png")


# ------------------------------------------------------------------ entrypoint


def main():
    predictor = SolomonoffPredictor(verbose=True, **PRIOR)

    environments = [
        Periodic([1, 0, 0, 0, 1]),
        Periodic([0, 1]),
        Bernoulli(0.8),
    ]

    results = []
    for env in environments:
        res = run_environment(predictor, env)
        final = np.median(res["regret"][:, -1])
        ess = np.median(res["ess"][:, -1])
        dl = res["description_length"]
        print(f"{env.name:>22}: regret@{HORIZON} = {final:7.2f} bits   "
              f"ESS = {ess:8.2f}   shortest survivor = "
              f"{'none' if dl is None else f'{dl:.0f} bits'}")
        results.append(res)

    plot(results)


if __name__ == "__main__":
    main()
