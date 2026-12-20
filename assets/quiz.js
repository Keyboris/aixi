// Reusable exercise widgets with immediate feedback. Include with <script src="../assets/quiz.js" defer></script>.
//
// Multiple choice:
//   <div class="exercise quiz" data-answer="2">            (1-based index of the right option)
//     <div class="q">Question</div>
//     <ol class="options"><li>…</li><li>…</li></ol>
//     <p class="explain">Shown once answered correctly.</p>
//   </div>
//
// Numeric (accepts "2/3", "4/6", "0.667"):
//   <div class="exercise numeric" data-answer="2/3" data-hint="Shown after a wrong answer.">
//     <div class="q">Question</div>
//     <p class="explain">Shown once answered correctly.</p>
//   </div>
(function () {
  function parseNumber(text) {
    const t = String(text).trim().replace(",", ".");
    if (!t) return NaN;
    if (t.includes("/")) {
      const [n, d] = t.split("/").map(Number);
      return d === 0 ? NaN : n / d;
    }
    return Number(t);
  }

  function setFeedback(el, ok, text) {
    el.className = "feedback " + (ok ? "right" : "wrong");
    el.textContent = text;
  }

  function multipleChoice(box) {
    const answer = Number(box.dataset.answer);
    const explain = box.querySelector(".explain");
    const feedback = document.createElement("p");
    feedback.className = "feedback";
    box.querySelector("ol.options").after(feedback);
    box.querySelectorAll("ol.options li").forEach((li, i) => {
      const button = document.createElement("button");
      button.type = "button";
      while (li.firstChild) button.appendChild(li.firstChild);
      li.appendChild(button);
      button.addEventListener("click", () => {
        if (i + 1 === answer) {
          button.classList.add("right");
          setFeedback(feedback, true, "Correct.");
          if (explain) explain.classList.add("shown");
        } else {
          button.classList.add("wrong");
          setFeedback(feedback, false, "Not that one. Try again.");
        }
      });
    });
  }

  function numeric(box) {
    const target = parseNumber(box.dataset.answer);
    const hint = box.dataset.hint || "Not quite. Try again.";
    const explain = box.querySelector(".explain");
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = '<input type="text" placeholder="e.g. 3/7" aria-label="answer">' +
                    '<button type="button" class="check">Check</button>';
    const feedback = document.createElement("p");
    feedback.className = "feedback";
    box.querySelector(".q").after(row, feedback);
    const input = row.querySelector("input");
    const check = () => {
      const value = parseNumber(input.value);
      if (Number.isNaN(value)) return setFeedback(feedback, false, "Enter a number or a fraction like 3/7.");
      if (Math.abs(value - target) < 5e-3) {
        setFeedback(feedback, true, "Correct.");
        if (explain) explain.classList.add("shown");
      } else {
        setFeedback(feedback, false, hint);
      }
    };
    row.querySelector("button").addEventListener("click", check);
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") check(); });
  }

  document.querySelectorAll(".exercise.quiz").forEach(multipleChoice);
  document.querySelectorAll(".exercise.numeric").forEach(numeric);
})();
