import random
 
from TMEnumerator import TMEnumerator
from encoder import Encoder
from solomonoff_predictor import SolomonoffPredictor
from turing_machine import TuringMachine
from universal_turing_machine import UniversalTuringMachine
from bounded_kolmogorov import bounded_kolmogorov


def emitter(bits):
    """A machine that emits `bits` one per step and then halts: state i writes bits[i], state len(bits) halts."""
    n = len(bits)
    table = []
    for state in range(n + 1):
        for _symbol in (0, 1):
            table.append((state + 1, bits[state], 1, 1) if state < n else (state, 0, 1, 0))
    return TuringMachine(tuple(range(n + 1)), 2, 0, tuple(table), 0, n)


def hand_built_predictor(pool, max_steps=10):
    """pool: list of (output_bits, number_of_copies). Skips sampling entirely."""
    return SolomonoffPredictor.from_machines([(emitter(bits), copies) for bits, copies in pool],
                                             max_steps)


def test_counts_are_the_weights():
    # A says 0, B and C say 1; drawn 2000/1000/1000 times, as a prior sampler would.
    p = hand_built_predictor([([0, 0], 2000), ([1, 0], 1000), ([1, 1], 1000)])
    assert p.predict_next() == 0.5          # the 0.333 from the double-counted version would fail here
    p.update(1)
    assert p.surviving_count == 2000
    assert p.predict_next() == 0.5          # B says 0, C says 1, equally many copies
    p.update(0)
    assert p.surviving_count == 1000
    p.update(0)                             # B's output is now exhausted
    assert p.predict_next() == 0.5          # nobody has an opinion -> fallback
    assert p.surviving_count == 0


def test_predict_does_not_consume_a_bit():
    # live machines are advanced lazily; asking twice must not step them twice
    p = hand_built_predictor([([1, 0, 1], 1)])
    assert p.predict_next() == 1.0
    assert p.predict_next() == 1.0
    p.update(1)
    assert p.predict_next() == 0.0


def test_restart_rewinds_the_pool():
    p = hand_built_predictor([([0, 1], 3), ([1, 1], 1)])
    first = p.predict_next()
    for bit in (1, 1):
        p.update(bit)
    p.restart()
    assert p.observations == [] and p.surviving_count == 4
    assert p.predict_next() == first == 0.25


def test_identical_draws_share_one_machine():
    e = TMEnumerator(25, 2000, random.Random(0))   # 25 bits: only the 2x2 class, 262144 machines
    p = SolomonoffPredictor(25, 20, enumerator=e)
    assert p.surviving_count == 2000
    assert len(p.candidate_programs) == len({c.string for c in p.candidate_programs})


def test_clone_is_independent():
    alt = TuringMachine((0, 1, 2), 2, 0, ALTERNATING, 0, 2)
    alt.reset("")
    alt.run_until_emit(10)
    twin = alt.clone()
    assert twin.run_until_emit(10) == ("emitted", 1)
    assert alt.output == [0] and twin.output == [0, 1]
    assert alt.run_until_emit(10) == ("emitted", 1)    # the original resumes where it was
    assert twin.tape is not alt.tape


def test_bounded_kolmogorov_skips_rejected_encodings():
    # used to crash on the empty string, the first candidate; no machine fits in 12 bits
    assert bounded_kolmogorov("1", 12, 10, UniversalTuringMachine()) == 13
 
 
def test_sampler_carries_the_prior():
    # the prior must show up in how often each length is drawn, since nothing reweights later
    e = TMEnumerator(115, rng=random.Random(0))
    enc = Encoder()
    n = 50000
    lengths = [len(enc.encode(e.sample())) for _ in range(n)]
    expected = e.length_distribution()
    for length, share in expected.items():
        observed = lengths.count(length) / n
        assert abs(observed - share) < 0.01, (length, observed, share)
 
 
def test_period_two_locks_on():
    p = SolomonoffPredictor(60, 50, enumerator=TMEnumerator(60, 200000, random.Random(1)))
    trace = []
    for bit in (0, 1) * 6:
        trace.append(round(p.predict_next(), 3))
        p.update(bit)
    print("trace:", trace, "survivors:", p.surviving_count)
    assert p.surviving_count > 0
    assert p.predict_next() < 0.5           # next bit of 0101... is 0
 
 
ALTERNATING = ((1, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (0, 1, 1, 1), (2, 0, 1, 0), (2, 0, 1, 0))
ONE_BIT = ((1, 1, 1, 1), (1, 1, 1, 1), (1, 0, 1, 0), (1, 0, 1, 0))
SILENT_LOOP = ((0, 0, 1, 0), (0, 0, 1, 0), (1, 0, 1, 0), (1, 0, 1, 0))   # runs forever, never emits
ZERO_ONLY = ((1, 0, 1, 1), (1, 0, 1, 1), (0, 0, 1, 1), (0, 0, 1, 1), (2, 0, 1, 0), (2, 0, 1, 0))
 
 
def test_run_reports_why_it_stopped():
    alt = TuringMachine((0, 1, 2), 2, 0, ALTERNATING, 0, 2)
    alt.reset("")
    assert alt.run(10, max_bits=6) is False
    assert (alt.get_output_as_string(), alt.status) == ("010101", "capped")
 
    one = TuringMachine((0, 1), 2, 0, ONE_BIT, 0, 1)
    one.reset("")
    assert one.run(10, max_bits=6) is True
    assert (one.get_output_as_string(), one.status) == ("1", "halted")
 
    silent = TuringMachine((0, 1), 2, 0, SILENT_LOOP, 0, 1)
    silent.reset("")
    assert silent.run(5, max_bits=3) is False
    assert (silent.get_output_as_string(), silent.status) == ("", "stalled")
 
 
def test_budget_is_per_bit_only_with_max_bits():
    alt = TuringMachine((0, 1, 2), 2, 0, ALTERNATING, 0, 2)
    alt.reset("")
    alt.run(10)                              # no max_bits: 10 is a TOTAL budget, as before
    assert alt.get_output_as_string() == "0101010101" and alt.status == "stalled"
    alt.reset("")
    alt.run(2, max_bits=50)                  # per-bit: 2 steps is plenty, it emits every step
    assert len(alt.output) == 50 and alt.status == "capped"


def test_zero_bits_still_refresh_the_per_bit_budget():
    #an emitted 0 is a bit like any other; a truthiness test on the emitted value would stall here
    zero = TuringMachine((0, 1, 2), 2, 0, ZERO_ONLY, 0, 2)
    zero.reset("")
    zero.run(2, max_bits=20)
    assert (zero.get_output_as_string(), zero.status) == ("0" * 20, "capped")


def test_run_until_emit_reproduces_run():
    expected = TuringMachine((0, 1, 2), 2, 0, ALTERNATING, 0, 2)
    expected.reset("")
    expected.run(10, max_bits=5)

    stepwise = TuringMachine((0, 1, 2), 2, 0, ALTERNATING, 0, 2)
    stepwise.reset("")
    bits = []
    for _ in range(5):
        outcome, bit = stepwise.run_until_emit(10)
        assert outcome == "emitted" and bit in (0, 1)
        bits.append(bit)
    assert bits == expected.output
    assert stepwise.status == "emitted"


def test_run_until_emit_silence_is_not_a_bit():
    silent = TuringMachine((0, 1), 2, 0, SILENT_LOOP, 0, 1)
    silent.reset("")
    assert silent.run_until_emit(5) == ("stalled", None)
    assert silent.output == [] and silent.status == "stalled"
    #and run() must not hang on the same machine under a bit cap
    silent.reset("")
    assert silent.run(5, max_bits=3) is False
    assert (silent.get_output_as_string(), silent.status) == ("", "stalled")


def test_run_until_emit_keeps_the_bit_from_a_halting_step():
    one = TuringMachine((0, 1), 2, 0, ONE_BIT, 0, 1)   #its first step emits 1 and enters halt
    one.reset("")
    assert one.run_until_emit(10) == ("emitted", 1)
    assert one.status == "emitted"
    assert one.run_until_emit(10) == ("halted", None)
    assert one.run_until_emit(10) == ("halted", None)


def test_run_until_emit_rejects_a_useless_budget():
    alt = TuringMachine((0, 1, 2), 2, 0, ALTERNATING, 0, 2)
    alt.reset("")
    for bad in (None, 0, -3):
        try:
            alt.run_until_emit(bad)
        except ValueError:
            continue
        raise AssertionError(f"budget {bad!r} was accepted")
 
 
if __name__ == "__main__":
    for t in (test_run_reports_why_it_stopped, test_budget_is_per_bit_only_with_max_bits,
              test_zero_bits_still_refresh_the_per_bit_budget,
              test_run_until_emit_reproduces_run, test_run_until_emit_silence_is_not_a_bit,
              test_run_until_emit_keeps_the_bit_from_a_halting_step,
              test_run_until_emit_rejects_a_useless_budget,
              test_clone_is_independent, test_bounded_kolmogorov_skips_rejected_encodings,
              test_counts_are_the_weights, test_predict_does_not_consume_a_bit,
              test_restart_rewinds_the_pool, test_identical_draws_share_one_machine,
              test_sampler_carries_the_prior, test_period_two_locks_on):
        t()
        print("ok", t.__name__)
