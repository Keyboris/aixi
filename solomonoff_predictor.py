from collections import Counter

from TMEnumerator import TMEnumerator
from encoder import Encoder
from turing_machine import TuringMachine

_UNKNOWN = object()  #the next bit has not been computed yet; None means "computed: no bit"


class _CandidateProgram:
    """One distinct sampled program, kept as a live machine and advanced one bit per observation.
    count is how many times the prior sampler drew it: the counts are the prior weights."""
    __slots__ = ("string", "machine", "count", "pending")

    def __init__(self, string: str, machine: TuringMachine, count: int = 1):
        self.string = string
        self.machine = machine
        self.count = count
        self.pending = _UNKNOWN

    def next_bit(self, budget: int) -> int | None:
        """The program's next bit, computed on first request and cached until update().
        None if it halts or runs past the per-bit step budget first."""
        if self.pending is _UNKNOWN:
            _, self.pending = self.machine.run_until_emit(budget)
        return self.pending

    def __repr__(self):
        return f"_CandidateProgram({self.string!r}, count={self.count}, status={self.machine.status})"


class SolomonoffPredictor:

    def __init__(self,
                max_program_length: int,
                max_number_of_steps: int,
                samples: int = 10000,
                enumerator: TMEnumerator = None,
                verbose: bool = False):

        if max_program_length < 0:
            raise ValueError("max_program_length must be non-negative")
        if max_number_of_steps is None or max_number_of_steps <= 0:
            raise ValueError("max_number_of_steps must be a positive integer")

        self.max_program_length = max_program_length
        #max_number_of_steps is a budget PER EMITTED BIT, i.e. per observation cycle
        self.max_number_of_steps = max_number_of_steps
        self.enumerator = (enumerator if enumerator is not None
                           else TMEnumerator(self.max_program_length, samples))

        #the same machine is drawn many times in the small classes; simulate it once and keep the count
        encoder = Encoder()
        machines, counts = {}, Counter()
        for tm in self.enumerator:
            program = encoder.encode(tm)
            if len(program) > self.max_program_length:
                continue
            machines.setdefault(program, tm)
            counts[program] += 1

        self._load([_CandidateProgram(s, tm, counts[s]) for s, tm in machines.items()])

        if verbose:
            print(self.enumerator.length_report([len(s) for s, c in counts.items() for _ in range(c)]))
            print(f"{len(self.candidate_programs)} distinct programs out of {self.surviving_count} draws")

    @classmethod
    def from_machines(cls, pool, max_number_of_steps: int) -> "SolomonoffPredictor":
        """Build a predictor from an explicit pool of (TuringMachine, count) pairs, skipping sampling."""
        predictor = cls.__new__(cls)
        predictor.max_program_length = None
        predictor.max_number_of_steps = max_number_of_steps
        predictor.enumerator = None
        encoder = Encoder()
        predictor._load([_CandidateProgram(encoder.encode(tm), tm, count) for tm, count in pool])
        return predictor

    def _load(self, candidates: list) -> None:
        self._prior = candidates
        self.restart()

    def restart(self) -> None:
        """Forget every observation: rewind each sampled machine to its initial configuration."""
        for candidate in self._prior:
            candidate.machine.reset("")
            candidate.pending = _UNKNOWN
        self.candidate_programs = list(self._prior)
        self.observations = []

    @property
    def surviving_count(self) -> int:
        """Total prior draws still consistent with the observations."""
        return sum(c.count for c in self.candidate_programs)

    # ------------------------------------------------------------ inference

    def update(self, observed_bit: int) -> None:
        if observed_bit not in (0, 1):
            raise ValueError(f"observed_bit must be 0 or 1, got {observed_bit!r}")

        budget = self.max_number_of_steps
        #a program that halted or stalled has no opinion, and that counts as disagreeing
        survivors = [c for c in self.candidate_programs if c.next_bit(budget) == observed_bit]
        for candidate in survivors:
            candidate.pending = _UNKNOWN

        self.candidate_programs = survivors
        self.observations.append(observed_bit)

    def predict_next(self) -> float:
        budget = self.max_number_of_steps
        votes_for_1 = 0
        live = 0
        #programs without a next bit are left out of both counts; counting them in the
        #denominator alone would bias every prediction towards 0
        for candidate in self.candidate_programs:
            bit = candidate.next_bit(budget)
            if bit is None:
                continue
            live += candidate.count
            votes_for_1 += candidate.count * bit

        if live == 0:
            return 0.5

        return votes_for_1 / live


def main():
    predictor = SolomonoffPredictor(max_program_length=115,
                                    max_number_of_steps=100,
                                    samples=2000000,
                                    verbose=True)

    for bit in (1,0,0,0,1,1,0,0,0,1,1,0,0,0,1,1,0,0,0,1):
        print(f"P(next=1) = {predictor.predict_next():.4f}  -> observed {bit}")
        predictor.update(bit)
        print(f"  survivors: {predictor.surviving_count} draws, "
              f"{len(predictor.candidate_programs)} distinct programs")

    print(f"P(next=1) = {predictor.predict_next():.4f}")


if __name__ == "__main__":
    main()
