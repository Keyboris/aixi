"""Toy environments for the agent.

An environment answers each action with a percept (observation, reward). Widths are fixed per
environment: action_bits, obs_bits, reward_bits. Percepts are encoded reward bits first, then
observation bits, as Hutter writes x_k = r_k o_k. Rewards are stored unsigned as reward + reward_offset.
"""

import random


def _bits(value: int, width: int, name: str) -> str:
    if not 0 <= value < 2 ** width:
        raise ValueError(f"{name} {value} does not fit in {width} bits")
    return f"{value:0{width}b}" if width else ""


class Environment:
    action_bits = 1
    obs_bits = 0
    reward_bits = 1
    reward_offset = 0

    def __init__(self, seed=None):
        self.reset(seed)

    def reset(self, seed=None) -> None:
        self.rng = random.Random(seed)

    @property
    def percept_bits(self) -> int:
        return self.obs_bits + self.reward_bits

    @property
    def actions(self) -> range:
        return range(2 ** self.action_bits)

    def step(self, action: int) -> tuple[int, int]:
        raise NotImplementedError

    def _check_action(self, action: int) -> None:
        if action not in self.actions:
            raise ValueError(f"action must be one of {list(self.actions)}, got {action!r}")

    # ------------------------------------------------------------ codec

    def encode_action(self, action: int) -> str:
        self._check_action(action)
        return _bits(action, self.action_bits, "action")

    def decode_action(self, bits: str) -> int:
        if len(bits) != self.action_bits:
            raise ValueError(f"expected {self.action_bits} action bits, got {bits!r}")
        return int(bits, 2) if bits else 0

    def encode_percept(self, observation: int, reward: int) -> str:
        return (_bits(reward + self.reward_offset, self.reward_bits, "stored reward")
                + _bits(observation, self.obs_bits, "observation"))

    def decode_percept(self, bits: str) -> tuple[int, int]:
        if len(bits) != self.percept_bits:
            raise ValueError(f"expected {self.percept_bits} percept bits, got {bits!r}")
        reward_part, obs_part = bits[:self.reward_bits], bits[self.reward_bits:]
        observation = int(obs_part, 2) if obs_part else 0
        return observation, int(reward_part, 2) - self.reward_offset


class DeterministicBandit(Environment):
    """r_k = a_k: playing 1 always pays. Nothing to observe. Optimal average reward 1."""

    def step(self, action: int) -> tuple[int, int]:
        self._check_action(action)
        return 0, action


class ArmThenCollect(Environment):
    """Hidden bit s_k = a_{k-1} (s_1 = 0); r_k = s_k and not a_k. Pressing 1 arms, pressing 0 then
    collects. Optimal play alternates 1, 0, ... for average reward 1/2. A planner needs a horizon of
    at least 2 to see that arming pays, and a discount below 1 to break the ties a finite horizon
    leaves between collecting now and waiting."""

    def reset(self, seed=None) -> None:
        super().reset(seed)
        self.armed = 0

    def step(self, action: int) -> tuple[int, int]:
        self._check_action(action)
        reward = int(self.armed == 1 and action == 0)
        self.armed = action
        return 0, reward


class CoinFlip(Environment):
    """Guess a biased coin: the action is the guess, the observation is the coin, reward 1 if the
    guess was right. Stochastic. Optimal average reward max(p, 1 - p)."""

    obs_bits = 1

    def __init__(self, p: float = 0.7, seed=None):
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be a probability")
        self.p = p
        super().__init__(seed)

    def step(self, action: int) -> tuple[int, int]:
        self._check_action(action)
        coin = 1 if self.rng.random() < self.p else 0
        return coin, int(action == coin)


def run_episode(policy, env: Environment, cycles: int) -> list:
    """Run policy(history) -> action against env. Returns the history as (action, observation, reward)."""
    history = []
    for _ in range(cycles):
        action = policy(history)
        observation, reward = env.step(action)
        history.append((action, observation, reward))
    return history


def random_policy(env: Environment, seed=None):
    rng = random.Random(seed)
    return lambda history: rng.choice(env.actions)


def average_reward(history: list) -> float:
    return sum(r for _, _, r in history) / len(history) if history else 0.0


def main():
    cycles = 10000
    cases = [
        (DeterministicBandit(seed=0), lambda h: 1, "always 1"),
        (ArmThenCollect(seed=0), lambda h: 1 - h[-1][0] if h else 1, "alternate 1, 0"),
        (CoinFlip(0.7, seed=0), lambda h: 1, "always guess 1"),
    ]
    for env, best, name in cases:
        env.reset(0)
        rand = average_reward(run_episode(random_policy(env, 0), env, cycles))
        env.reset(0)
        good = average_reward(run_episode(best, env, cycles))
        print(f"{type(env).__name__:>20}: random {rand:.3f}   {name} {good:.3f}")


if __name__ == "__main__":
    main()
