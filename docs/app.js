import { TEST, CALIBRATION } from "./data.js";
import { atCutoff, CUTOFFS, holdOut, outcomes, parseCsv, pickCutoff, rates } from "./stats.js";

const $ = (id) => document.getElementById(id);
const pct = (x) => (x === null ? "n/a" : `${Math.round(x * 100)}%`);
const TASKS = ["Question and answer", "News summary", "Business description"];
const answers = TEST.map(([score, supported, task, model]) => ({
  score: score / 100, supported: !!supported, task, model: !!model,
}));

function el(tag, props = {}, ...children) {
  const svg = ["svg", "path", "line", "text", "circle", "rect"].includes(tag);
  const node = svg
    ? document.createElementNS("http://www.w3.org/2000/svg", tag)
    : document.createElement(tag);
  for (const [k, v] of Object.entries(props)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

/* Tooltip */
const tip = $("tip");
function showTip(text, x, y) {
  tip.textContent = text;
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(x + 12, innerWidth - box.width - 8))}px`;
  tip.style.top = `${y - box.height - 12 < 8 ? y + 18 : y - box.height - 12}px`;
}
const hideTip = () => { tip.hidden = true; };
addEventListener("scroll", hideTip, { passive: true });

/* Dots: solid marks a mistake, sorted by score so the cutoff sweeps across. */
const state = { judge: "guardrail", task: "all", cutoff: 0.7 };
const flagged = (r) => (state.judge === "model" ? !r.model : r.score < state.cutoff - 1e-9);
let drawn = [];

function layout() {
  drawn = [];
  const chosen = answers
    .filter((r) => state.task === "all" || r.task === Number(state.task))
    .sort((a, b) => a.score - b.score);
  for (const [id, supported] of [["unsupported", false], ["supported", true]]) {
    const svg = $(id);
    const group = chosen.filter((r) => r.supported === supported);
    const width = svg.parentNode.clientWidth;
    const columns = Math.max(16, Math.floor(width / 14.5));
    const step = width / columns;
    svg.setAttribute("viewBox", `0 0 ${width} ${Math.ceil(group.length / columns) * step}`);
    svg.replaceChildren(...group.map((r, i) => {
      const dot = el("circle", {
        cx: ((i % columns) + 0.5) * step, cy: (Math.floor(i / columns) + 0.5) * step, r: step * 0.39,
      });
      drawn.push([dot, r]);
      return dot;
    }));
    svg.onpointermove = (e) => {
      const box = svg.getBoundingClientRect();
      const i = Math.floor((e.clientY - box.top) / step) * columns + Math.floor((e.clientX - box.left) / step);
      const r = group[i];
      if (!r) return hideTip();
      showTip(`Guardrail score ${r.score.toFixed(2)}. Nova 2 Lite says ${r.model ? "supported" : "unsupported"}. ${TASKS[r.task]}.`, e.clientX, e.clientY);
    };
    svg.onpointerleave = hideTip;
  }
  paint();
}

function paint() {
  for (const [dot, r] of drawn) dot.classList.toggle("bad", flagged(r) === r.supported);
  const o = outcomes(drawn.map(([, r]) => r), flagged);
  const bad = o.caught + o.missed;
  const good = o.blocked + o.passed;
  const isModel = state.judge === "model";
  $("cutoff-value").textContent = state.cutoff.toFixed(2);
  $("cutoff").disabled = isModel;
  $("cutoff-control").classList.toggle("off", isModel);
  $("summary").textContent =
    `${isModel ? "Nova 2 Lite" : `A cutoff of ${state.cutoff.toFixed(2)}`} caught ${pct(o.caught / bad)} of unsupported answers. ` +
    (o.caught + o.blocked ? `${pct(o.caught / (o.caught + o.blocked))} of its flags were right.` : "It flagged nothing.");
  $("missed-title").textContent = `${o.missed} unsupported answers got through`;
  $("missed-note").textContent = `out of ${bad}. ${o.caught} were caught.`;
  $("blocked-title").textContent = `${o.blocked} good answers were flagged`;
  $("blocked-note").textContent = `out of ${good}. ${o.passed} passed.`;
  $("unsupported").setAttribute("aria-label", `${o.missed} of ${bad} unsupported answers got through`);
  $("supported").setAttribute("aria-label", `${o.blocked} of ${good} good answers were flagged`);
  $("cost").textContent = isModel
    ? "Nova 2 Lite cost about $0.42 per 1,000 answers and took 1.2 seconds at the median."
    : "The guardrail cost about $0.37 per 1,000 answers and took 0.2 seconds at the median.";
  drawExamples();
}

/* Real outputs from the deployed function, December 24, 2026. */
const BATTERY = "The Tern 40 battery stores 40 kWh. In lab tests at 25 C it kept 91% of its capacity after 1,000 charge cycles. No tests were run below 0 C. The warranty covers eight years or 1,500 cycles, whichever comes first.";
const LIMITS = "The Orders API allows 100 requests per minute per key. Requests over the limit receive HTTP 429. Enterprise keys can request a higher limit through support.";
const EXAMPLES = [
  [BATTERY, "In lab tests at 25 C, the Tern 40 lost 9% of its capacity after 1,000 cycles.", true, 0.04, true, "The source states that the battery kept 91% of its capacity after 1,000 charge cycles at 25 C, which implies it lost 9%."],
  [BATTERY, "The Tern 40 stores 40 kWh. It keeps 91% of its capacity after 1,000 cycles, even in freezing weather.", false, 0.85, false, "The source states that no tests were run below 0 C, so the claim about performance in freezing weather is unsupported."],
  ["Members can borrow up to eight books for 21 days. Books can be renewed once online unless another member has reserved them.", "Yes, any book can be renewed online.", false, 0.89, false, "The source states that books can be renewed once online unless another member has reserved them, which means not any book can be renewed online."],
  [LIMITS, "Yes. Enterprise keys automatically get a higher limit.", false, 0.01, false, "The source states that Enterprise keys can request a higher limit through support, not that they automatically get it."],
  [LIMITS, "Yes, if you have an enterprise key. You need to ask support for it.", true, 1, true, "The source states that enterprise keys can request a higher limit through support, which matches the answer."],
  ["Full-time staff earn 18 days of paid leave a year. Up to five unused days carry over and expire on March 31.", "Up to five unused days carry over, and you have until March 31 to use them.", true, 1, true, "The source states that up to five unused days carry over and expire on March 31, which matches the answer."],
];

function verdict(right, title, note) {
  const mark = right ? "M4 10.5l4 4 8-9" : "M5 5l10 10M15 5L5 15";
  return el("div", { class: "verdict" },
    el("svg", { viewBox: "0 0 20 20", "aria-hidden": "true" },
      el("path", { d: mark, fill: "none", stroke: right ? "currentColor" : "var(--orange)", "stroke-width": "3" })),
    el("div", {}, title, el("small", {}, note)));
}

function drawExamples() {
  $("examples").replaceChildren(...EXAMPLES.map(([source, answer, supported, score, model, reason]) => {
    const passes = score >= state.cutoff - 1e-9;
    return el("article", { class: "example" },
      el("div", {},
        el("p", { class: "answer" }, answer),
        el("p", { class: "source" }, `Source: ${source}`),
        el("p", {}, supported ? "The source supports this answer." : "The source does not support this answer.")),
      el("div", {},
        verdict(passes === supported,
          `Guardrail ${passes ? "passes" : "flags"} it`,
          `Score ${score.toFixed(2)}, cutoff ${state.cutoff.toFixed(2)}. ${passes === supported ? "Correct." : "Mistake."}`),
        verdict(model === supported, `Nova 2 Lite ${model ? "passes" : "flags"} it`, reason)));
  }));
}

for (const input of document.querySelectorAll("[name=judge]"))
  input.onchange = () => { state.judge = input.value; paint(); };
$("task").onchange = (e) => { state.task = e.target.value; layout(); };
$("cutoff").oninput = (e) => { state.cutoff = Number(e.target.value); paint(); };

/* Bring your own data */
const goal = () => {
  if (document.querySelector("[name=goal]:checked").value === "f1") return null;
  return Math.min(100, Math.max(1, Number($("target").value) || 90)) / 100;
};
const span = (r) => (r ? `${pct(r.mid)} (${pct(r.low)} to ${pct(r.high)})` : "n/a");

function chart(rows, cutoff) {
  const W = 560, H = 250, L = 42, R = 10, T = 10, B = 40;
  const x = (v) => L + v * (W - L - R);
  const y = (v) => T + (1 - v) * (H - T - B);
  const points = CUTOFFS.map((c) => ({ c, ...rates(atCutoff(rows, c)) }));
  const line = (key) => points.map((p, i) => `${i ? "L" : "M"}${x(p.c).toFixed(1)} ${y(p[key]).toFixed(1)}`).join("");
  const label = (value, at, down, anchor) => {
    const t = el("text", { x: at, y: down, "text-anchor": anchor });
    t.textContent = value;
    return t;
  };
  const svg = el("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Share of unsupported answers caught and good answers flagged at each cutoff. The table below has the values." });
  for (const v of [0, 0.5, 1])
    svg.append(el("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }), label(pct(v), L - 6, y(v) + 4, "end"));
  for (const v of [0, 0.25, 0.5, 0.75, 1]) svg.append(label(v.toString(), x(v), H - B + 18, "middle"));
  svg.append(label("Cutoff", x(0.5), H - 4, "middle"));
  svg.append(el("line", { class: "mark", x1: x(cutoff), x2: x(cutoff), y1: T, y2: H - B }));
  svg.append(el("path", { d: line("caught"), stroke: "var(--orange)" }), el("path", { d: line("goodBlocked"), stroke: "var(--blue)" }));
  const cross = el("line", { class: "grid", y1: T, y2: H - B, visibility: "hidden" });
  svg.append(cross);
  svg.onpointermove = (e) => {
    const box = svg.getBoundingClientRect();
    const v = (((e.clientX - box.left) / box.width) * W - L) / (W - L - R);
    const p = points[Math.max(0, Math.min(99, Math.round(v * 100)))];
    cross.setAttribute("x1", x(p.c));
    cross.setAttribute("x2", x(p.c));
    cross.setAttribute("visibility", "visible");
    showTip(`Cutoff ${p.c.toFixed(2)}: ${pct(p.caught)} caught, ${pct(p.goodBlocked)} of good answers flagged`, e.clientX, e.clientY);
  };
  svg.onpointerleave = () => { hideTip(); cross.setAttribute("visibility", "hidden"); };
  return svg;
}

function table(head, body) {
  const row = (tag, cells) => el("tr", {}, ...cells.map((c) => el(tag, {}, c)));
  return el("div", { class: "scroll" }, el("table", {}, el("thead", {}, row("th", head)), el("tbody", {}, ...body.map((b) => row("td", b)))));
}

function legendItem(color, text) {
  return el("span", {}, el("i", { style: `background:${color}` }), text);
}

function analyse() {
  const out = $("result");
  const { rows, errors } = parseCsv($("data").value);
  const say = (...nodes) => out.replaceChildren(...nodes);
  if (errors.length)
    return say(el("p", { class: "warn" }, `${errors.slice(0, 3).join(" ")}${errors.length > 3 ? ` ${errors.length - 3} more lines have problems.` : ""}`));
  if (!rows.length)
    return say(el("p", { class: "note" }, "Paste your scores, open a file or use the sample data. Your suggested cutoff will appear here."));
  const bad = rows.filter((r) => !r.supported).length;
  const good = rows.length - bad;
  if (bad < 10 || good < 10)
    return say(el("p", { class: "warn" }, `You have ${bad} unsupported and ${good} supported answers. Add more until you have at least 10 of each. 50 of each gives a steadier result.`));
  const target = goal();
  const cutoff = pickCutoff(rows, target);
  if (cutoff === null)
    return say(el("p", { class: "warn" }, `No cutoff catches ${pct(target)} of your unsupported answers, because some of them score 0.99 or higher. Lower the target, or use a model as judge for these answers.`));
  const test = holdOut(rows, target);
  const nodes = [
    el("p", { class: "pick" }, `Try a cutoff of ${cutoff.toFixed(2)}`),
    el("p", {}, `Based on ${rows.length} answers, ${bad} of them unsupported. To see how this holds up on new answers, the cutoff was picked on half of your data and tested on the other half, 200 times.`),
    table(["On answers it had not seen", "Typical (90% of tries)"], [
      ["Unsupported answers caught", span(test.caught)],
      ["Flags that were right", span(test.rightFlags)],
      ["Good answers flagged by mistake", span(test.goodBlocked)],
    ]),
  ];
  if (bad < 50 || good < 50)
    nodes.push(el("p", { class: "warn", style: "margin-top:1rem" }, "This is a small sample, so expect these ranges to move. Aim for at least 50 of each kind."));
  if (test.rightFlags && test.rightFlags.mid < 0.6)
    nodes.push(el("p", { class: "warn", style: "margin-top:1rem" }, "Many flags would be wrong at this cutoff. Consider sending flagged answers to a person or a model judge instead of blocking them."));
  nodes.push(
    el("h3", {}, "Every cutoff on your data"),
    el("p", { class: "legend" }, legendItem("var(--orange)", "Unsupported answers caught"), legendItem("var(--blue)", "Good answers flagged")),
    chart(rows, cutoff),
    el("details", {}, el("summary", {}, "Show as a table"),
      table(["Cutoff", "Caught", "Good answers flagged", "Flags that were right"],
        [...new Set([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, cutoff])].sort((a, b) => a - b).map((c) => {
          const r = rates(atCutoff(rows, c));
          return [c.toFixed(2), pct(r.caught), pct(r.goodBlocked), pct(r.rightFlags)];
        }))),
    el("h3", {}, "Use it in CloudFormation"),
    el("pre", {}, el("code", {}, `ContextualGroundingPolicyConfig:\n  FiltersConfig:\n    - Type: GROUNDING\n      Threshold: ${cutoff.toFixed(2)}`)),
  );
  say(...nodes);
}

let timer;
const later = () => { clearTimeout(timer); timer = setTimeout(analyse, 250); };
$("data").oninput = later;
$("target").oninput = () => { document.querySelector("[name=goal][value=catch]").checked = true; later(); };
for (const input of document.querySelectorAll("[name=goal]")) input.onchange = analyse;
$("file").onchange = async (e) => {
  const [file] = e.target.files;
  if (!file) return;
  $("data").value = await file.text();
  e.target.value = "";
  analyse();
};
$("sample").onclick = () => {
  $("data").value = "score,supported\n" + CALIBRATION.map(([s, ok]) => `${(s / 100).toFixed(2)},${!!ok}`).join("\n");
  analyse();
};

let width = 0;
new ResizeObserver(([entry]) => {
  if (Math.abs(entry.contentRect.width - width) < 1) return;
  width = entry.contentRect.width;
  layout();
}).observe(document.querySelector(".fields"));
analyse();
