"""An expectimax agent over the sampled Turing machine mixture.

The value of a history with m cycles left is

    V_m(h) = max_a  sum_x  xi(x | h, a) * (r(x) + gamma * V_{m-1}(h a x)),    V_0(h) = 0,

where xi(x | h, a) is the share of surviving draws that emit percept x after action a. Each
program is deterministic, so a chance node only branches on percepts some survivor actually
emits, and each child pool holds exactly the programs consistent with that branch: the tree
does the filtering itself, on clones, and the model is never modified while planning.

gamma = 1 is Hutter's undiscounted m-horizon sum. A finite horizon can leave ties that cost reward:
in ArmThenCollect, collecting now and waiting are worth the same whenever the window ends on the
right parity. Any gamma < 1 makes earlier reward worth slightly more and breaks those ties.
"""

import random
from collections import Counter
from fractions import Fraction

from solomonoff_predictor import SolomonoffPredictor, branch


def expectimax(pool, horizon: int, actions, reward_of, percept_bits: int, budget: int,
               discount=1) -> Fraction:
    """V_horizon for a pool of (machine, count) pairs. Exact if discount is an int or Fraction.
    An action on which no program has an opinion is worth 0 (its probability mass is lost)."""
    if horizon == 0 or not pool:
        return Fraction(0)
    return max(action_values(pool, horizon, actions, reward_of, percept_bits, budget, discount).values())


def action_values(pool, horizon: int, actions, reward_of, percept_bits: int, budget: int,
                  discount=1) -> dict:
    """{action: expected total reward over the next `horizon` cycles if that action is played now}."""
    values = {}
    for action in actions:
        groups = branch(pool, action, percept_bits, budget)
        live = sum(count for members in groups.values() for _, count in members)
        value = Fraction(0)
        for percept, members in groups.items():
            weight = Fraction(sum(count for _, count in members), live)
            future = expectimax(members, horizon - 1, actions, reward_of, percept_bits, budget, discount)
            value += weight * (reward_of(percept) + discount * future)
        values[action] = value  # stays 0 if live == 0
    return values


def sample_pool(pool, size: int, rng: random.Random) -> list:
    """`size` draws from the posterior (programs weighted by their counts), merged back into
    (machine, count) pairs. Used to bound planning cost and memory on a large pool."""
    machines = [machine for machine, _ in pool]
    weights = [count for _, count in pool]
    drawn = Counter(rng.choices(range(len(pool)), weights=weights, k=size))
    return [(machines[i], n) for i, n in drawn.items()]


class Agent:
    """Plans with expectimax over `model`'s survivors, acts, and conditions the model on the result.

    horizon: cycles to look ahead. discount: gamma, 1 for the undiscounted sum (keep it a Fraction
    to keep values exact). epsilon: probability of a uniformly random action instead.
    plan_limit: if more than this many draws survive, plan on a posterior sample of that size."""

    def __init__(self, model: SolomonoffPredictor, env, horizon: int = 1, discount=1,
                 epsilon: float = 0.0, plan_limit: int | None = 5000, seed=None):
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        if model.action_bits != env.action_bits or model.percept_bits != env.percept_bits:
            raise ValueError("model and environment disagree on action or percept width")
        self.model = model
        self.env = env
        self.horizon = horizon
        self.discount = discount
        self.epsilon = epsilon
        self.plan_limit = plan_limit
        self.rng = random.Random(seed)
        self.last_values = {}

    def values(self) -> dict:
        """{action (int): expected reward over the horizon} for the current history."""
        pool = self.model.pool()
        if self.plan_limit is not None and self.model.surviving_count > self.plan_limit:
            pool = sample_pool(pool, self.plan_limit, self.rng)
        encoded = {self.env.encode_action(a): a for a in self.env.actions}
        reward_of = lambda bits: self.env.decode_percept(bits)[1]
        values = action_values(pool, self.horizon, list(encoded), reward_of,
                               self.model.percept_bits, self.model.max_number_of_steps, self.discount)
        return {encoded[bits]: v for bits, v in values.items()}

    def act(self) -> int:
        if self.rng.random() < self.epsilon:
            self.last_values = {}
            return self.rng.choice(self.env.actions)
        self.last_values = self.values()
        best = max(self.last_values.values())
        return self.rng.choice([a for a, v in self.last_values.items() if v == best])  # random tie-break

    def observe(self, action: int, observation: int, reward: int) -> None:
        self.model.update(self.env.encode_percept(observation, reward), self.env.encode_action(action))


def run_agent(agent: Agent, env, cycles: int, log=None) -> list:
    """Play `cycles` cycles. Returns the history as (action, observation, reward)."""
    history = []
    for k in range(1, cycles + 1):
        action = agent.act()
        observation, reward = env.step(action)
        agent.observe(action, observation, reward)
        history.append((action, observation, reward))
        if log is not None:
            log(k, action, reward, agent)
    return history


def main():
    from TMEnumerator import TMEnumerator
    from environments import ArmThenCollect, DeterministicBandit, average_reward, random_policy, run_episode

    def show(k, action, reward, agent):
        if k <= 10 or k % 50 == 0:
            values = {a: round(float(v), 3) for a, v in agent.last_values.items()}
            print(f"  k={k:>3}: values {values or 'explored'} -> a={action}, r={reward}, "
                  f"survivors {agent.model.surviving_count}")

    for env, length, samples, horizon, cycles in ((DeterministicBandit(seed=0), 25, 20000, 1, 200),
                                                   (ArmThenCollect(seed=0), 60, 200000, 2, 300)):
        name = type(env).__name__
        model = SolomonoffPredictor(length, 20, enumerator=TMEnumerator(length, samples, random.Random(0)),
                                    action_bits=env.action_bits, percept_bits=env.percept_bits)
        agent = Agent(model, env, horizon=horizon, discount=Fraction(9, 10), epsilon=0.05, seed=0)
        print(f"{name}: {length}-bit prior, {samples} draws, horizon {horizon}")
        history = run_agent(agent, env, cycles, log=show)
        env.reset(0)
        baseline = average_reward(run_episode(random_policy(env, 0), env, cycles))
        print(f"  agent average reward {average_reward(history):.3f}, "
              f"last 100 cycles {average_reward(history[-100:]):.3f}, random {baseline:.3f}\n")


if __name__ == "__main__":
    main()
