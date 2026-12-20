from collections import defaultdict

class TuringMachine:
    def __init__(self, states, alphabet_length, blank_index, transition, start, halt):
        self.states = states  # i will flatten a 2d array and represent the whole thing as an array. given the key pair (i,c), the correct index in an array
                              # will be i * k + l where K is the size of the alphabet and l is the index of c in the alphabet
        self.alphabet = [x for x in range(0, alphabet_length)]
        self.blank_index = blank_index
        self.transition = transition  # each entry is (new_state, new_symbol, direction, emit)
        self.start = start
        self.halt = halt

    def __repr__(self) -> str:
        rows = [f"TuringMachine(states={len(self.states)}, alphabet={len(self.alphabet)}, "
                f"start=q{self.start}, halt=q{self.halt}, blank={self.blank_index})"]
        for index, (new_state, new_symbol, direction, emit) in enumerate(self.transition):
            state, symbol = divmod(index, len(self.alphabet))
            move = "R" if direction else "L"
            rows.append(f"  (q{state}, {symbol}) -> "
                        f"(q{new_state}, write={new_symbol}, move={move}, emit={emit})")
        if getattr(self, "tape", None) is not None:
            rows.append(f"  runtime: state=q{self.current_state}, head={self.head_pos}, "
                        f"status={self.status}, output={self.get_output_as_string()!r}")
        return "\n".join(rows)

    def step(self) -> tuple[bool, int | None]:
        if self.current_state == self.halt:
            return (True, None)

        transition_index = self.current_state * len(self.alphabet) + self.tape[self.head_pos]
        (next_state, symbol_to_write, direction, emit) = self.transition[transition_index]

        self.tape[self.head_pos] = symbol_to_write
        self.current_state = next_state

        #the machine chooses what it writes, so symbol % 2 still lets it emit either bit,
        #and the stream stays binary whatever the alphabet size is; None means this step emitted nothing
        bit = symbol_to_write % 2 if emit else None
        if bit is not None:
            self.output.append(bit)

        if direction == 0:
            self.head_pos -= 1
        else: 
            self.head_pos += 1
        
        return (next_state == self.halt, bit)


    def run(self, max_steps, max_bits=None) -> bool:
        if max_steps is None:
            raise ValueError("max steps must be a number")

        steps_left = max_steps
        while True:
            if max_bits is not None and len(self.output) >= max_bits:
                self.status = "capped"
                return False
            if steps_left <= 0:
                self.status = "stalled"
                return False

            halted, emitted = self.step()
            steps_left -= 1

            if halted:
                self.status = "halted"
                return True
            #an emitted 0 must refresh the per-bit budget, so test for absence, not truthiness
            if emitted is not None and max_bits is not None:
                steps_left = max_steps


    def run_until_emit(self, budget) -> tuple[str, int | None]:

        if budget is None or budget <= 0:
            raise ValueError("budget must be a positive integer")
        if self.current_state == self.halt:
            self.status = "halted"
            return ("halted", None)

        for _ in range(budget):
            halt, bit = self.step()
            if bit is not None:
                self.status = "emitted"
                return ("emitted", bit)
            if halt:
                self.status = "halted"
                return ("halted", None)
        self.status = "stalled"
        return ("stalled", None)

    def feed(self, symbols) -> None:
        """Give the machine its input for this cycle (option A): write the symbols onto the tape,
        starting at the cell under the head. The head does not move, so the next step reads symbols[0]."""
        for offset, symbol in enumerate(symbols):
            if symbol not in self.alphabet:
                raise ValueError(f"symbol {symbol!r} is not in the alphabet")
            self.tape[self.head_pos + offset] = symbol

    def run_cycle(self, action: str, percept_bits: int, budget: int) -> str | None:
        """One interaction cycle: feed the action bits, then run until percept_bits bits are emitted.
        budget is per emitted bit. Returns the emitted percept as a bit string, or None if the
        machine halts or stalls before the percept is complete (it has no opinion this cycle)."""
        self.feed([int(bit) for bit in action])
        bits = []
        for _ in range(percept_bits):
            _, bit = self.run_until_emit(budget)
            if bit is None:
                return None
            bits.append(str(bit))
        return "".join(bits)

    def get_tape_as_string(self) -> str:
        return "".join(f"{val}" for pos, val in sorted(self.tape.items()))

    def get_output_as_string(self) -> str:
        return "".join(str(bit) for bit in self.output)

    def clone(self) -> "TuringMachine":
        """An independent copy of the machine, including its runtime configuration if it has one.
        The description (states, alphabet, transition table) is never mutated, so it is shared."""
        twin = TuringMachine.__new__(TuringMachine)
        twin.__dict__.update(self.__dict__)
        if getattr(self, "tape", None) is not None:
            twin.tape = self.tape.copy()
            twin.output = list(self.output)
        return twin

    def reset(self, input_string: str):
        blank = self.alphabet[self.blank_index]
        program_dict = defaultdict(lambda: blank)
        for pos, c in enumerate(input_string):
            if (int(c) not in self.alphabet):
                raise ValueError(f"character {c} at position {pos} is not in alphabet")
            program_dict[pos] = int(c)

        self.tape = program_dict
        self.head_pos = 0
        self.current_state = self.start
        self.output = []
        self.status = None

def main():
    #emits 0,1,0,1,... forever: two working states (0 and 1) ping pong, state 2 is the halt state
    alternating = TuringMachine((0, 1, 2), 2, 0,
                                ((1, 0, 1, 1), (1, 0, 1, 1),
                                 (0, 1, 1, 1), (0, 1, 1, 1),
                                 (2, 0, 1, 0), (2, 0, 1, 0)), 0, 2)
    alternating.reset("")
    print(f"halted={alternating.run(10)} output={alternating.get_output_as_string()}")

    #emits a single 1 and halts
    one_bit = TuringMachine((0, 1), 2, 0,
                            ((1, 1, 1, 1), (1, 1, 1, 1),
                             (1, 0, 1, 0), (1, 0, 1, 0)), 0, 1)
    one_bit.reset("")
    print(f"halted={one_bit.run(10)} output={one_bit.get_output_as_string()}")


if __name__ == "__main__":
    main()