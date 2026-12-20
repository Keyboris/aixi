from environments import (ArmThenCollect, CoinFlip, DeterministicBandit, Environment,
                          average_reward, random_policy, run_episode)


class Wide(Environment):
    """Codec stress case: 2 action bits, 2 observation bits, 3 reward bits, rewards in [-4, 3]."""
    action_bits = 2
    obs_bits = 2
    reward_bits = 3
    reward_offset = 4


def all_envs():
    return [DeterministicBandit(seed=0), ArmThenCollect(seed=0), CoinFlip(0.7, seed=0), Wide(seed=0)]


def test_percept_codec_round_trips():
    for env in all_envs():
        rewards = range(-env.reward_offset, 2 ** env.reward_bits - env.reward_offset)
        for o in range(2 ** env.obs_bits):
            for r in rewards:
                bits = env.encode_percept(o, r)
                assert len(bits) == env.percept_bits
                assert env.decode_percept(bits) == (o, r)


def test_reward_bits_come_first():
    env = Wide()
    assert env.encode_percept(observation=1, reward=-4) == "000" + "01"
    assert CoinFlip().encode_percept(observation=1, reward=0) == "01"


def test_action_codec_round_trips():
    for env in all_envs():
        for a in env.actions:
            bits = env.encode_action(a)
            assert len(bits) == env.action_bits and env.decode_action(bits) == a


def test_out_of_range_values_are_rejected():
    env = DeterministicBandit()
    for bad in (lambda: env.step(2), lambda: env.encode_action(-1),
                lambda: env.encode_percept(0, 2), lambda: env.encode_percept(1, 0),
                lambda: env.decode_percept("10")):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("an out-of-range value was accepted")


def test_random_agent_baselines():
    # bandit and coin flip: a random guess is right half the time; arm-then-collect: (1/2)(1/2)
    for env, expected in ((DeterministicBandit(), 0.5), (ArmThenCollect(), 0.25), (CoinFlip(0.7), 0.5)):
        env.reset(1)
        got = average_reward(run_episode(random_policy(env, 1), env, 10000))
        assert abs(got - expected) < 0.02, (type(env).__name__, got)


def test_optimal_policies():
    env = DeterministicBandit()
    assert average_reward(run_episode(lambda h: 1, env, 100)) == 1.0
    env = ArmThenCollect()
    assert average_reward(run_episode(lambda h: 1 - h[-1][0] if h else 1, env, 100)) == 0.5
    env = CoinFlip(0.7, seed=3)
    assert abs(average_reward(run_episode(lambda h: 1, env, 10000)) - 0.7) < 0.02


def test_arm_then_collect_needs_the_arm():
    env = ArmThenCollect()
    assert [env.step(a)[1] for a in (0, 0, 1, 1, 0, 0)] == [0, 0, 0, 0, 1, 0]


def test_seeded_runs_repeat():
    def episode():
        env = CoinFlip(0.6, seed=9)
        return run_episode(random_policy(env, 4), env, 50)
    assert episode() == episode()


if __name__ == "__main__":
    for name, t in list(globals().items()):
        if name.startswith("test_") and callable(t):
            t()
            print("ok", name)
