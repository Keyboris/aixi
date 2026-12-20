// A pool of *stateful* deterministic hypotheses, to show the difference between a hypothetical
// query ("what would you emit if I played a?") and a real commit ("I played a, the environment
// answered x"). With "clone before each query" off, queries run on the real configuration, the way
// a live machine would if next_bit were simply given the action, and the damage becomes visible.
//
// Usage:
//   StatefulPoolSim(element, {
//     actions: [0, 1], percepts: [0, 1], perceptLabel: x => "r=" + x,
//     hypotheses: [{ name, count, init: () => state, step: (state, a) => [nextState, x],
//                    show: state => "text" }],
//     environment: { name, init: () => state, step: (state, a) => [nextState, x] },
//     history: [0, ...],          // optional actions to commit before the learner starts
//   });
// States must be plain JSON values: clone = JSON round trip, which mirrors TuringMachine.clone().
function StatefulPoolSim(root, cfg) {
  const label = cfg.perceptLabel || ((x) => "x=" + x);
  const copy = (s) => JSON.parse(JSON.stringify(s));
  let real, runs, alive, history, envState, useClone = true, log, lastQuery;
  // runs[i]: cycles the real machine has been advanced; a real TM's configuration encodes this too

  function reset() {
    real = cfg.hypotheses.map((h) => h.init());
    runs = cfg.hypotheses.map(() => 0);
    alive = cfg.hypotheses.map(() => true);
    history = [];
    envState = cfg.environment.init();
    log = [];
    lastQuery = cfg.hypotheses.map(() => "");
    (cfg.history || []).forEach((a) => commit(a, true));
    render();
  }

  // the configuration each hypothesis *should* be in: replay its own rule over the real history
  function trueState(i) {
    let s = cfg.hypotheses[i].init();
    history.forEach((step) => { s = cfg.hypotheses[i].step(s, step.a)[0]; });
    return s;
  }

  function xiFrom(states, a) {
    let total = 0, ones = new Map(cfg.percepts.map((x) => [x, 0]));
    cfg.hypotheses.forEach((h, i) => {
      if (!alive[i]) return;
      const x = h.step(copy(states[i]), a)[1];
      total += h.count;
      ones.set(x, ones.get(x) + h.count);
    });
    return { total, ones };
  }

  function query(a) {
    const truth = xiFrom(cfg.hypotheses.map((h, i) => trueState(i)), a);
    let total = 0, ones = new Map(cfg.percepts.map((x) => [x, 0]));
    cfg.hypotheses.forEach((h, i) => {
      if (!alive[i]) return;
      const start = useClone ? copy(real[i]) : real[i];
      const [next, x] = h.step(start, a);
      if (!useClone) { real[i] = next; runs[i] += 1; }   // the query advanced the real machine
      lastQuery[i] = `a=${a} → ${label(x)}`;
      total += h.count;
      ones.set(x, ones.get(x) + h.count);
    });
    const target = cfg.percepts[cfg.percepts.length - 1];
    const got = `${ones.get(target)}/${total}`, want = `${truth.ones.get(target)}/${truth.total}`;
    log.unshift({ text: `query a = ${a}:  ξ(${label(target)} | h, a = ${a}) = ${got}`,
                  ok: got === want, want });
    render();
  }

  function commit(a, silent) {
    const [nextEnv, x] = cfg.environment.step(envState, a);
    envState = nextEnv;
    cfg.hypotheses.forEach((h, i) => {
      if (!alive[i]) return;
      const [next, emitted] = h.step(real[i], a);
      real[i] = next;
      runs[i] += 1;
      if (emitted !== x) alive[i] = false;
    });
    history.push({ a, x });
    lastQuery = cfg.hypotheses.map(() => "");
    if (!silent) {
      log.unshift({ text: `commit a = ${a}: environment answered ${label(x)}`, ok: true, commit: true });
      render();
    }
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
    const k = history.length + 1;

    const box = el("input", { type: "checkbox", checked: useClone ? "checked" : false,
      onchange: (e) => { useClone = e.target.checked; reset(); } });
    root.append(el("div", { class: "controls" },
      cfg.actions.map((a) => el("button", { class: "btn ghost", type: "button", onclick: () => query(a) }, `query a = ${a}`)),
      cfg.actions.map((a) => el("button", { class: "btn act", type: "button", onclick: () => commit(a) }, `commit a = ${a}`)),
      el("button", { class: "btn ghost", type: "button", onclick: reset }, "reset"),
      el("label", { class: "small" }, box, " clone before each query")));

    const tape = el("div", { class: "tape" });
    history.forEach((step, j) => {
      tape.append(el("div", { class: "cell a" }, step.a, el("small", {}, "a" + (j + 1))));
      tape.append(el("div", { class: "cell x" }, label(step.x), el("small", {}, "x" + (j + 1))));
    });
    tape.append(el("div", { class: "cell next" }, "?", el("small", {}, "a" + k)));
    root.append(el("div", { class: "small" }, "real history h"), tape);

    const rows = cfg.hypotheses.map((h, i) => {
      const corrupted = alive[i] && (runs[i] !== history.length ||
                                     JSON.stringify(real[i]) !== JSON.stringify(trueState(i)));
      return el("tr", { class: alive[i] ? "" : "dead" },
        el("td", {}, h.name), el("td", {}, h.count),
        el("td", {}, h.show(real[i]), el("br"), el("span", { class: corrupted ? "feedback wrong" : "small" },
          `has run ${runs[i]} cycle${runs[i] === 1 ? "" : "s"}, history has ${history.length}`)),
        el("td", {}, alive[i] ? lastQuery[i] : "–"),
        el("td", { class: "status" }, alive[i] ? (corrupted ? "survivor, configuration corrupted" : "survivor") : "eliminated"));
    });
    root.append(el("table", {},
      el("thead", {}, el("tr", {}, el("th", {}, "hypothesis"), el("th", {}, "draws"),
        el("th", {}, "real configuration"), el("th", {}, "last query"), el("th", {}, "status"))),
      el("tbody", {}, rows)));

    const list = el("div", { style: "margin-top:.8rem" });
    log.slice(0, 8).forEach((entry) => list.append(el("div", { class: entry.commit ? "small" : "feedback " + (entry.ok ? "right" : "wrong") },
      entry.text, entry.commit || entry.ok ? "" : `   (correct: ${entry.want})`)));
    root.append(list);
  }

  reset();
}
