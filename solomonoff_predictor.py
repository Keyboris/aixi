from collections import Counter

from TMEnumerator import TMEnumerator
from encoder import Encoder
from turing_machine import TuringMachine


class _CandidateProgram:
    """One distinct sampled program, kept as a live machine and advanced one cycle per observation.
    count is how many times the prior sampler drew it: the counts are the prior weights."""
    __slots__ = ("string", "machine", "count", "queries")

    def __init__(self, string: str, machine: TuringMachine, count: int = 1):
        self.string = string
        self.machine = machine
        self.count = count
        self.queries = {}  #action -> the percept this program would emit after it (None: no opinion)

    def query(self, action: str, percept_bits: int, budget: int) -> str | None:
        """The percept the program would emit if fed `action` now. Computed on a clone, so the real
        machine does not move; cached per action until the next commit."""
        if action not in self.queries:
            self.queries[action] = self.machine.clone().run_cycle(action, percept_bits, budget)
        return self.queries[action]

    def __repr__(self):
        return f"_CandidateProgram({self.string!r}, count={self.count}, status={self.machine.status})"


def branch(pool, action: str, percept_bits: int, budget: int) -> dict:
    """Split a pool of (machine, count) pairs by the percept each would emit after `action`.

    Every machine is cloned and the clone is advanced one cycle, so the pool itself never moves.
    Returns {percept: [(advanced clone, count), ...]}. Clones that halt or stall are dropped:
    they have no opinion on this action."""
    groups = {}
    for machine, count in pool:
        twin = machine.clone()
        percept = twin.run_cycle(action, percept_bits, budget)
        if percept is not None:
            groups.setdefault(percept, []).append((twin, count))
    return groups


class SolomonoffPredictor:
    """Action-conditional mixture over sampled Turing machines.

    Each cycle the agent's action (action_bits bits) is written under each machine's head and the
    machine runs until it emits percept_bits bits (option A).
    predict(action) gives xi(x | h, action); update(percept, action) commits a real cycle.
    With action_bits=0 and percept_bits=1 this is plain sequence prediction (predict_next)."""

    def __init__(self,
                max_program_length: int,
                max_number_of_steps: int,
                samples: int = 10000,
                enumerator: TMEnumerator = None,
                verbose: bool = False,
                action_bits: int = 0,
                percept_bits: int = 1):

        if max_program_length < 0:
            raise ValueError("max_program_length must be non-negative")
        if max_number_of_steps is None or max_number_of_steps <= 0:
            raise ValueError("max_number_of_steps must be a positive integer")

        self.max_program_length = max_program_length
        self._set_widths(max_number_of_steps, action_bits, percept_bits)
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
    def from_machines(cls, pool, max_number_of_steps: int,
                      action_bits: int = 0, percept_bits: int = 1) -> "SolomonoffPredictor":
        """Build a predictor from an explicit pool of (TuringMachine, count) pairs, skipping sampling."""
        predictor = cls.__new__(cls)
        predictor.max_program_length = None
        predictor.enumerator = None
        predictor._set_widths(max_number_of_steps, action_bits, percept_bits)
        encoder = Encoder()
        predictor._load([_CandidateProgram(encoder.encode(tm), tm, count) for tm, count in pool])
        return predictor

    def _set_widths(self, max_number_of_steps: int, action_bits: int, percept_bits: int) -> None:
        if action_bits < 0:
            raise ValueError("action_bits must be non-negative")
        if percept_bits < 1:
            raise ValueError("percept_bits must be at least 1")
        #max_number_of_steps is a budget PER EMITTED BIT
        self.max_number_of_steps = max_number_of_steps
        self.action_bits = action_bits
        self.percept_bits = percept_bits

    def _load(self, candidates: list) -> None:
        self._prior = candidates
        self.restart()

    def restart(self) -> None:
        """Forget every observation: rewind each sampled machine to its initial configuration."""
        for candidate in self._prior:
            candidate.machine.reset("")
            candidate.queries = {}
        self.candidate_programs = list(self._prior)
        self.history = []  #(action, percept) bit strings, one pair per committed cycle

    def pool(self) -> list:
        """The survivors as (machine, count) pairs, for planning. Pass it to branch(), which only
        advances clones; do not step these machines directly."""
        return [(c.machine, c.count) for c in self.candidate_programs]

    @property
    def surviving_count(self) -> int:
        """Total prior draws still consistent with the history."""
        return sum(c.count for c in self.candidate_programs)

    @staticmethod
    def _as_bits(value, width: int, name: str) -> str:
        if isinstance(value, int) and not isinstance(value, bool) and width == 1 and value in (0, 1):
            value = str(value)
        if not isinstance(value, str) or len(value) != width or set(value) - {"0", "1"}:
            raise ValueError(f"{name} must be a string of {width} bits, got {value!r}")
        return value

    # ------------------------------------------------------------ inference

    def predict(self, action: str = "") -> dict:
        """xi(x | h, action) for every percept x that some survivor would emit.
        Query only: runs clones, so no real machine moves. Survivors that would halt or stall are
        left out of both counts. Empty dict if no survivor has an opinion."""
        action = self._as_bits(action, self.action_bits, "action")
        tally, live = Counter(), 0
        for candidate in self.candidate_programs:
            percept = candidate.query(action, self.percept_bits, self.max_number_of_steps)
            if percept is None:
                continue
            tally[percept] += candidate.count
            live += candidate.count
        return {percept: n / live for percept, n in tally.items()}

    def update(self, percept, action: str = "") -> None:
        """Commit a real cycle: the agent played `action` and the environment answered `percept`.
        Feeds the action to every surviving real machine and keeps those that emit exactly `percept`."""
        percept = self._as_bits(percept, self.percept_bits, "percept")
        action = self._as_bits(action, self.action_bits, "action")

        survivors = []
        for candidate in self.candidate_programs:
            #a query already showed this program disagrees or has no opinion: skip the rerun
            if candidate.queries.get(action, percept) != percept:
                continue
            if candidate.machine.run_cycle(action, self.percept_bits, self.max_number_of_steps) == percept:
                candidate.queries = {}
                survivors.append(candidate)

        self.candidate_programs = survivors
        self.history.append((action, percept))

    def predict_next(self) -> float:
        """Sequence prediction (no actions, 1-bit percepts): P(next bit = 1), or 0.5 if no survivor
        has an opinion."""
        if self.action_bits != 0 or self.percept_bits != 1:
            raise ValueError("predict_next is for sequence prediction; use predict(action)")
        distribution = self.predict("")
        return distribution.get("1", 0.0) if distribution else 0.5


def main():
    from environments import DeterministicBandit

    #the agent-environment loop with random actions: the model learns r = a from the 2x2 class
    env = DeterministicBandit(seed=0)
    model = SolomonoffPredictor(max_program_length=25, max_number_of_steps=20, samples=20000,
                                action_bits=env.action_bits, percept_bits=env.percept_bits)
    print(f"bandit: {len(model.candidate_programs)} distinct programs")
    for k in range(1, 9):
        a = env.rng.randrange(2)
        query = {b: model.predict(env.encode_action(b)).get("1", 0.0) for b in env.actions}
        o, r = env.step(a)
        model.update(env.encode_percept(o, r), env.encode_action(a))
        print(f"  k={k}: xi(r=1|h,a=0)={query[0]:.3f} xi(r=1|h,a=1)={query[1]:.3f} "
              f"-> played {a}, got r={r}, survivors: {model.surviving_count} draws")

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
