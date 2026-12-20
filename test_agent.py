import random
from fractions import Fraction

from TMEnumerator import TMEnumerator
from agent import Agent, action_values, expectimax, run_agent, sample_pool
from environments import ArmThenCollect, DeterministicBandit, average_reward
from solomonoff_predictor import SolomonoffPredictor, branch
from test_predictor import configuration, lesson_pool
from turing_machine import TuringMachine

# ArmThenCollect under option A: q0 = previous action 0, q1 = previous action 1, q2 halts.
# Emits r = (previous action) and not (current action), then remembers the current action.
ARM_THEN_COLLECT = TuringMachine((0, 1, 2), 2, 0, ((0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1),
                                                   (2, 0, 1, 0), (2, 0, 1, 0)), 0, 2)

BITS = ["0", "1"]
REWARD = int  # 1-bit percepts: the percept is the reward


def values(pool, horizon):
    return action_values(pool, horizon, BITS, REWARD, 1, 10)


def true_model():
    """A one-machine pool: the true environment as the model (AImu)."""
    return SolomonoffPredictor.from_machines([(ARM_THEN_COLLECT.clone(), 1)], 10, action_bits=1, percept_bits=1)


def test_branch_splits_by_percept_and_is_pure():
    p = lesson_pool()
    pool = p.pool()
    before = [configuration(m) for m, _ in pool]
    groups = branch(pool, "1", 1, 10)
    assert {x: sum(c for _, c in g) for x, g in groups.items()} == {"0": 7, "1": 6}
    assert [configuration(m) for m, _ in pool] == before


def test_horizon_one_is_a_tie():
    assert values(lesson_pool().pool(), 1) == {"0": Fraction(6, 13), "1": Fraction(6, 13)}


def test_horizon_two_matches_the_hand_calculation():
    # a1 = 1: r1 = 1 (6/13) -> always-1 and copy remain, a2 = 1 pays 1 for sure: 2
    #         r1 = 0 (7/13) -> always-0, flip, echo(prev=1) remain, a2 = 0 pays 3/7: 3/7
    # a1 = 0: r1 = 1 (6/13) -> 2;  r1 = 0 (7/13) -> always-0, copy, echo(prev=0), a2 = 1 pays 2/7
    assert values(lesson_pool().pool(), 2) == {"1": Fraction(15, 13), "0": Fraction(14, 13)}


def test_planning_leaves_the_model_untouched():
    p = lesson_pool()
    before = [configuration(c.machine) for c in p.candidate_programs]
    expectimax(p.pool(), 3, BITS, REWARD, 1, 10)
    assert [configuration(c.machine) for c in p.candidate_programs] == before
    assert p.surviving_count == 13


def test_no_opinion_is_worth_zero():
    silent = TuringMachine((0, 1), 2, 0, ((0, 0, 1, 0), (0, 0, 1, 0), (1, 0, 1, 0), (1, 0, 1, 0)), 0, 1)
    silent.reset("")
    assert values([(silent, 5)], 2) == {"0": 0, "1": 0}
    assert expectimax([], 3, BITS, REWARD, 1, 10) == 0


def test_true_model_needs_horizon_two_to_arm():
    pool = true_model().pool()
    assert values(pool, 1) == {"0": 0, "1": 0}               # unarmed: nothing pays now
    assert values(pool, 2) == {"0": 0, "1": 1}               # arming pays next cycle
    armed = true_model()
    armed.update("0", "1")                                   # play 1, get 0: now armed
    assert values(armed.pool(), 1) == {"0": 1, "1": 0}


def test_finite_horizons_tie_on_arm_then_collect():
    # undiscounted: whenever the window ends on the wrong parity, collecting now and waiting tie
    for m in range(1, 7):
        unarmed, armed = true_model(), true_model()
        armed.update("0", "1")
        u, a = values(unarmed.pool(), m), values(armed.pool(), m)
        assert (u["0"] == u["1"]) == (m % 2 == 1)
        assert (a["0"] == a["1"]) == (m % 2 == 0)


def test_discount_breaks_the_ties():
    gamma = Fraction(9, 10)
    unarmed, armed = true_model(), true_model()
    armed.update("0", "1")
    assert action_values(unarmed.pool(), 2, BITS, REWARD, 1, 10, gamma) == {"0": 0, "1": gamma}
    assert action_values(armed.pool(), 2, BITS, REWARD, 1, 10, gamma) == {"0": 1, "1": gamma}


def test_true_model_agent_is_optimal_on_arm_then_collect():
    env = ArmThenCollect()
    agent = Agent(true_model(), env, horizon=2, discount=Fraction(9, 10), seed=0)
    history = run_agent(agent, env, 100)
    assert average_reward(history) == 0.5
    assert [a for a, _, _ in history[:6]] == [1, 0, 1, 0, 1, 0]


def test_undiscounted_horizon_two_wastes_cycles():
    env = ArmThenCollect()
    history = run_agent(Agent(true_model(), env, horizon=2, seed=0), env, 400)
    assert average_reward(history) < 0.45


def test_horizon_one_agent_cannot_find_the_arm():
    # with no lookahead every action looks worthless from the unarmed state, so the agent only
    # collects by chance (random tie-breaks) and is beaten by horizon 2
    env = ArmThenCollect()
    myopic = average_reward(run_agent(Agent(true_model(), env, horizon=1, seed=1), env, 400))
    assert myopic < 0.4


def test_sample_pool_keeps_the_total_and_follows_the_counts():
    rng = random.Random(0)
    pool = [("a", 900), ("b", 100)]
    drawn = dict(sample_pool(pool, 10000, rng))
    assert sum(drawn.values()) == 10000
    assert abs(drawn["a"] / 10000 - 0.9) < 0.02


def test_agent_learns_the_bandit():
    env = DeterministicBandit(seed=0)
    model = SolomonoffPredictor(25, 20, enumerator=TMEnumerator(25, 20000, random.Random(0)),
                                action_bits=1, percept_bits=1)
    history = run_agent(Agent(model, env, horizon=1, epsilon=0.05, seed=0), env, 200)
    assert average_reward(history[-100:]) > 0.9                # random play averages 0.5


def test_agent_learns_arm_then_collect():
    # needs a 3x2 machine (60-bit prior) and a horizon of 2; random play averages 0.25, optimal 0.5
    env = ArmThenCollect(seed=0)
    model = SolomonoffPredictor(60, 20, enumerator=TMEnumerator(60, 200000, random.Random(0)),
                                action_bits=1, percept_bits=1)
    agent = Agent(model, env, horizon=2, discount=Fraction(9, 10), epsilon=0.05, seed=0)
    history = run_agent(agent, env, 300)
    assert average_reward(history[-100:]) > 0.45


def test_widths_must_match():
    env = DeterministicBandit()
    model = SolomonoffPredictor.from_machines([], 10, action_bits=1, percept_bits=2)
    try:
        Agent(model, env)
    except ValueError:
        return
    raise AssertionError("an agent was built with mismatched widths")


if __name__ == "__main__":
    for name, t in list(globals().items()):
        if name.startswith("test_") and callable(t):
            t()
            print("ok", name)
