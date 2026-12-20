// Interactive agent–environment loop over a small, hand-built pool of deterministic hypotheses.
// The learner plays the agent: picks an action, the hidden true environment returns a percept,
// hypotheses that predicted a different percept are eliminated, and the model's predictive
// distribution xi(x | h, a) is shown for every candidate next action.
//
// Usage:
//   <div id="sim"></div>
//   <script src="../assets/mixture-sim.js"></script>
//   <script>
//     MixtureSim(document.getElementById("sim"), {
//       actions: [0, 1],
//       percepts: [0, 1],                        // every possible percept value
//       perceptLabel: x => "r=" + x,
//       hypotheses: [{ name, rule, count, f: (a, history) => x }],   // history: [{a, x}, ...]
//       environments: [{ name, f }], environment: 0,                 // the true environment
//     });
//   </script>
function MixtureSim(root, cfg) {
  const label = cfg.perceptLabel || ((x) => "x=" + x);
  let history, deadAt, envIndex = cfg.environment || 0;

  function reset() {
    history = [];
    deadAt = cfg.hypotheses.map(() => null);
    render();
  }

  function alive(i) { return deadAt[i] === null; }

  function xi(a) {
    // xi(x | h, a) = (draws of survivors that emit x) / (draws of all survivors)
    let total = 0;
    const byPercept = new Map(cfg.percepts.map((x) => [x, 0]));
    cfg.hypotheses.forEach((hyp, i) => {
      if (!alive(i)) return;
      const x = hyp.f(a, history);
      total += hyp.count;
      byPercept.set(x, (byPercept.get(x) || 0) + hyp.count);
    });
    return { total, byPercept };
  }

  function play(a) {
    const x = cfg.environments[envIndex].f(a, history);
    cfg.hypotheses.forEach((hyp, i) => {
      if (alive(i) && hyp.f(a, history) !== x) deadAt[i] = history.length + 1;
    });
    history.push({ a, x });
    render();
  }

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => {
      if (k === "class") node.className = v;
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v);
    });
    children.flat().forEach((c) => node.append(c instanceof Node ? c : document.createTextNode(String(c))));
    return node;
  }

  function sub(base, k) { return el("span", {}, base, el("sub", {}, k)); }

  function render() {
    root.className = "sim";
    root.replaceChildren();
    const k = history.length + 1;

    // controls
    const select = el("select", { onchange: (e) => { envIndex = Number(e.target.value); reset(); } },
      cfg.environments.map((env, i) => {
        const o = el("option", { value: i }, env.name);
        if (i === envIndex) o.selected = true;
        return o;
      }));
    root.append(el("div", { class: "controls" },
      cfg.actions.map((a) => el("button", { class: "btn act", type: "button", onclick: () => play(a) },
        "play ", sub("a", k), " = " + a)),
      el("button", { class: "btn ghost", type: "button", onclick: reset }, "reset"),
      el("span", { class: "small" }, "true environment, hidden from the agent: "), select));

    // history tape
    const tape = el("div", { class: "tape" });
    if (!history.length) tape.append(el("span", { class: "empty" }, "history h is empty (k = 1)"));
    history.forEach((step, j) => {
      tape.append(el("div", { class: "cell a" }, step.a, el("small", {}, "a" + (j + 1))));
      tape.append(el("div", { class: "cell x" }, label(step.x), el("small", {}, "x" + (j + 1))));
    });
    tape.append(el("div", { class: "cell next" }, "?", el("small", {}, "a" + k)));
    root.append(el("div", { class: "small" }, "history ", el("i", {}, "h"), " = a", el("sub", {}, "1"),
      "x", el("sub", {}, "1"), " … a", el("sub", {}, k - 1), "x", el("sub", {}, k - 1)), tape);

    // predictive distribution for each candidate action
    const pred = el("div", { class: "pred" });
    cfg.actions.forEach((a) => {
      const { total, byPercept } = xi(a);
      cfg.percepts.forEach((x) => {
        const n = byPercept.get(x) || 0;
        const share = total ? n / total : 0;
        pred.append(
          el("span", {}, "ξ(", label(x), " | h, ", sub("a", k), " = " + a + ")"),
          el("div", { class: "bar" }, el("span", { style: `width:${(share * 100).toFixed(1)}%` })),
          el("span", {}, total ? `${n}/${total}` : "no survivors"));
      });
    });
    root.append(el("div", { class: "small" }, "model's prediction for the next percept, for each action you could play"), pred);

    // hypothesis pool
    const head = el("tr", {}, el("th", {}, "hypothesis"), el("th", {}, "rule"), el("th", {}, "draws"),
      cfg.actions.map((a) => el("th", {}, "emits if ", sub("a", k), " = " + a)), el("th", {}, "status"));
    const rows = cfg.hypotheses.map((hyp, i) => el("tr", { class: alive(i) ? "" : "dead" },
      el("td", {}, hyp.name), el("td", {}, hyp.rule), el("td", {}, hyp.count),
      cfg.actions.map((a) => el("td", {}, alive(i) ? label(hyp.f(a, history)) : "–")),
      el("td", { class: "status" }, alive(i) ? "survivor" : `eliminated at k = ${deadAt[i]}`)));
    root.append(el("table", {}, el("thead", {}, head), el("tbody", {}, rows)));
  }

  reset();
}
