// Step-by-step Turing machine with the repo's exact semantics (turing_machine.py):
//   index = state * k + tape[head]; entry = [new_state, new_symbol, direction, emit]
//   write new_symbol, go to new_state, emit new_symbol % 2 if emit, move L (0) or R (1).
// Actions are fed by writing the action symbol into the cell under the head (option A), after
// which the machine runs until it has emitted lX bits (one percept).
//
// Usage:
//   TMStepper(element, {
//     lX: 1, actions: [0, 1], budget: 100,
//     machines: [{ name, n, k, blank, start, halt, table: [[ns, sym, dir, emit], ...], note }],
//   });
function TMStepper(root, cfg) {
  const lX = cfg.lX || 1, budget = cfg.budget || 100;
  let m, tape, head, state, phase, emitted, cycles, lastRow, steps, message, current = 0;

  function reset() {
    m = cfg.machines[current];
    tape = new Map();
    head = 0; state = m.start; phase = "await"; emitted = []; cycles = []; lastRow = null; steps = 0;
    message = "Waiting for the agent's action. Feeding it writes the action symbol under the head.";
    render();
  }

  const read = (pos) => (tape.has(pos) ? tape.get(pos) : m.blank);

  function feed(a) {
    tape.set(head, a);
    cycles.push({ a, bits: [], steps: 0 });
    emitted = [];
    phase = "run";
    message = `Wrote ${a} into cell ${head}. Now run until the machine emits ${lX} bit${lX > 1 ? "s" : ""}.`;
    render();
  }

  function step() {
    if (state === m.halt) { phase = "dead"; message = "The machine is in its halt state: no percept, so it has no opinion and is eliminated."; return false; }
    const index = state * m.k + read(head);
    const [ns, sym, dir, emit] = m.table[index];
    lastRow = index;
    tape.set(head, sym);
    state = ns;
    head += dir === 0 ? -1 : 1;
    const cycle = cycles[cycles.length - 1];
    cycle.steps += 1;
    if (emit) {
      cycle.bits.push(sym % 2);
      emitted.push(sym % 2);
      if (emitted.length === lX) {
        phase = "await";
        message = `Percept complete: emitted ${emitted.join("")}. Waiting for the next action.`;
        return false;
      }
    }
    if (state === m.halt) { phase = "dead"; message = "Entered the halt state before finishing the percept: no opinion, eliminated."; return false; }
    message = emit ? `Emitted ${sym % 2}; percept not complete yet.` : "No emission on this step.";
    return true;
  }

  function stepOnce() { step(); render(); }

  function runToPercept() {
    const cycle = cycles[cycles.length - 1];
    while (phase === "run") {
      if (cycle.steps >= budget) { phase = "dead"; message = `No percept within ${budget} steps: stalled, eliminated.`; break; }
      if (!step()) break;
    }
    render();
  }

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => {
      if (k === "class") node.className = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else if (v !== false) node.setAttribute(k, v);
    });
    children.flat().forEach((c) => node.append(c instanceof Node ? c : document.createTextNode(String(c))));
    return node;
  }

  function render() {
    root.className = "sim";
    root.replaceChildren();

    const select = el("select", { onchange: (e) => { current = Number(e.target.value); reset(); } },
      cfg.machines.map((mc, i) => { const o = el("option", { value: i }, mc.name); if (i === current) o.selected = true; return o; }));
    root.append(el("div", { class: "controls" },
      cfg.actions.map((a) => el("button", { class: "btn act", type: "button", disabled: phase !== "await" ? "disabled" : false,
        onclick: () => feed(a) }, `feed a = ${a}`)),
      el("button", { class: "btn ghost", type: "button", disabled: phase !== "run" ? "disabled" : false, onclick: stepOnce }, "step"),
      el("button", { class: "btn ghost", type: "button", disabled: phase !== "run" ? "disabled" : false, onclick: runToPercept }, "run to percept"),
      el("button", { class: "btn ghost", type: "button", onclick: reset }, "reset"),
      el("span", { class: "small" }, "machine: "), select));
    if (m.note) root.append(el("div", { class: "small", style: "margin-bottom:.6rem" }, m.note));

    // tape window
    const positions = [...tape.keys(), head];
    const lo = Math.min(...positions) - 2, hi = Math.max(...positions) + 2;
    const tapeRow = el("div", { class: "tape" });
    for (let p = lo; p <= hi; p++) {
      const cell = el("div", { class: "cell" + (p === head ? " next" : ""), style: p === head ? "" : "background:var(--panel)" },
        read(p), el("small", {}, p === head ? `head q${state}` : `cell ${p}`));
      tapeRow.append(cell);
    }
    root.append(el("div", { class: "small" }, `work tape (blank = ${m.blank}), state q${state}, halt = q${m.halt}`), tapeRow);
    root.append(el("p", { class: "feedback " + (phase === "dead" ? "wrong" : "right") }, message));

    // transition table, last-used row highlighted
    const rows = m.table.map(([ns, sym, dir, emit], i) => {
      const q = Math.floor(i / m.k), s = i % m.k;
      const style = i === lastRow ? "background:var(--act-soft)" : (q === m.halt ? "color:#aaa" : "");
      return el("tr", { style }, el("td", {}, `(q${q}, ${s})`), el("td", {}, `q${ns}`), el("td", {}, sym),
        el("td", {}, dir ? "R" : "L"), el("td", {}, emit ? `yes → ${sym % 2}` : "no"));
    });
    root.append(el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "(state, read)"), el("th", {}, "next state"),
      el("th", {}, "write"), el("th", {}, "move"), el("th", {}, "emit"))), el("tbody", {}, rows)));

    // cycle log
    const log = el("div", { class: "tape", style: "margin-top:.8rem" });
    if (!cycles.length) log.append(el("span", { class: "empty" }, "no cycles yet"));
    cycles.forEach((c, j) => {
      log.append(el("div", { class: "cell a" }, c.a, el("small", {}, "a" + (j + 1))));
      log.append(el("div", { class: "cell x" }, c.bits.length === lX ? c.bits.join("") : "…", el("small", {}, `x${j + 1} · ${c.steps} st`)));
    });
    root.append(el("div", { class: "small" }, "history produced so far"), log);
  }

  reset();
}
