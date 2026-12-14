const $ = (id) => document.getElementById(id);
const data = await (await fetch("data.json")).json();
const { receipts, systems } = data;
const tuned = "adapter-enforced";

const FILTERS = {
  all: ["all 200 receipts", () => true],
  tuned: ["where the tuned model is wrong", (r) => r.slips[tuned].wrong],
  haiku: ["where Claude Haiku is wrong", (r) => r.slips.haiku.wrong],
  sonnet: ["where Claude Sonnet is wrong", (r) => r.slips.sonnet.wrong],
  split: ["where the two disagree on being right", (r) => !r.slips[tuned].wrong !== !r.slips.haiku.wrong],
  person: ["sent to a person by the import check", (r) => r.slips[tuned].problems.length],
};
const state = { filter: "all", at: 0, system: tuned };

/** Builds an element. Text always goes in as text, never as markup. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const number = (value) => (typeof value === "number" ? value.toLocaleString("en-US") : value);

/** Words for a screen reader, which does not announce a strike-through or the pen colour. */
const spoken = (text) => el("span", { className: "visually-hidden" }, text);

/** A value as the model gave it, corrected in pen when the label says otherwise. */
function value(given, label, shown = number) {
  const print = (v) => (v === null ? "none" : shown(v));
  if (given === label) return given === null ? [] : [print(given)];
  return [el("del", {}, spoken("read: "), print(given)), " ", el("ins", {}, spoken("label: "), print(label))];
}

const sameName = (a, b) => [a, b].map((n) => (n ?? "").toLowerCase().split(/\s+/).sort().join(" ")).reduce((x, y) => x === y);

function itemLine([label, given]) {
  if (!given) return el("div", { className: "item" }, el("ins", {}, `missed: ${label.name ?? "no name"}, ${number(label.line_price) ?? "no price"}`));
  if (!label) return el("div", { className: "item" }, el("del", {}, spoken("read: "), `${given.name ?? "no name"}, ${number(given.line_price) ?? "no price"}`), " ", el("ins", {}, spoken("label: "), "not an item"));
  const name = sameName(given.name, label.name) ? [given.name ?? "no name"] : value(given.name, label.name);
  const left = [...value(given.quantity, label.quantity, (v) => `${number(v)} x`), " ", ...value(given.unit_price, label.unit_price), " "];
  const discount = value(given.discount, label.discount, (v) => `−${number(v)}`);
  return el("div", { className: "item" },
    el("div", { className: "name" }, ...name),
    el("div", { className: "values" }, el("span", {}, ...left, ...(discount.length ? [" ", ...discount] : [])),
      el("span", { className: "price" }, ...value(given.line_price, label.line_price))));
}

function drawSlip({ valid, items, summary, problems }) {
  const slip = $("slip");
  slip.classList.toggle("person", problems.length > 0);
  if (!valid) {
    slip.replaceChildren(el("p", { className: "route" }, "The answer did not fit the schema, so there is no record. A person has to type this one in."));
    return;
  }
  const sums = summary.filter(([, label, given]) => label !== null || given !== null).map(([field, label, given]) =>
    el("div", { className: field }, el("dt", {}, field), el("dd", {}, ...value(given, label))));
  const route = problems.length
    ? [el("strong", {}, "Goes to a person"), el("ul", {}, ...problems.map((p) => el("li", {}, p)))]
    : [el("strong", {}, "Goes straight into the books"), el("br"), "The lines and totals add up."];
  slip.replaceChildren(...items.map(itemLine), el("dl", { className: "sum" }, ...sums), el("div", { className: "route" }, ...route));
}

function draw() {
  const list = receipts.filter(FILTERS[state.filter][1]);
  state.at = Math.min(Math.max(state.at, 0), Math.max(list.length - 1, 0));
  const receipt = list[state.at];
  $("place").textContent = list.length ? `Receipt ${state.at + 1} of ${list.length}` : "No receipts";
  $("previous").disabled = state.at === 0;
  $("next").disabled = state.at >= list.length - 1;
  if (!receipt) return;
  $("text").textContent = receipt.text;
  $("systems").replaceChildren(...Object.entries(systems).map(([id, name]) => {
    const { wrong, valid } = receipt.slips[id];
    const verdict = !valid ? "no valid record" : wrong ? `${wrong} wrong` : "all right";
    const button = el("button", { type: "button", onclick: () => { state.system = id; draw(); $("systems").querySelector("[aria-pressed=true]").focus(); } },
      name, el("span", {}, verdict));
    button.setAttribute("aria-pressed", id === state.system);
    return button;
  }));
  drawSlip(receipt.slips[state.system]);
}

$("filter").append(...Object.entries(FILTERS).map(([id, [name, keep]]) => el("option", { value: id }, `${name} (${receipts.filter(keep).length})`)));
$("filter").onchange = (event) => { Object.assign(state, { filter: event.target.value, at: 0 }); draw(); };
$("previous").onclick = () => { state.at--; draw(); };
$("next").onclick = () => { state.at++; draw(); };
draw();

/* Charts */

const svg = (tag, attributes, ...children) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, v] of Object.entries(attributes)) node.setAttribute(key, v);
  node.append(...children);
  return node;
};

/**
 * Lines over a shared log x axis. `lines` are { name, color, points, dashed, labelAt }.
 * Pointing or using the arrow keys shows every value at the nearest x.
 */
function chart(box, { xs, ticks, yTicks, y, lines, xLabel, read, title }) {
  const paint = () => {
    const width = box.clientWidth, height = 300, left = 56, right = 30, top = 18, bottom = 44;
    const span = (value, [low, high], from, to) => from + ((value - low) / (high - low)) * (to - from);
    const px = (x) => span(Math.log(x), [Math.log(xs[0]), Math.log(xs.at(-1))], left + 8, width - right - 8);
    const py = (value) => span(y.log ? Math.log(value) : value, y.log ? yTicksEnds().map(Math.log) : yTicksEnds(), height - bottom, top);
    function yTicksEnds() { return [yTicks[0], yTicks.at(-1)]; }
    const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, height, role: "img", "aria-label": title, tabindex: 0 });
    for (const tick of yTicks) {
      root.append(svg("line", { class: "grid", x1: left, x2: width - right, y1: py(tick), y2: py(tick) }),
        svg("text", { x: left - 8, y: py(tick) + 4, "text-anchor": "end" }, y.format(tick)));
    }
    for (const tick of ticks) root.append(svg("text", { x: px(tick), y: height - bottom + 18, "text-anchor": "middle" }, number(tick)));
    root.append(svg("text", { x: (left + width - right) / 2, y: height - 8, "text-anchor": "middle" }, xLabel));
    for (const { name, color, points, dashed, labelAt, labelUp = 8, before, dots } of lines) {
      const path = points.map(([x, value], i) => `${i ? "L" : "M"}${px(x)} ${py(value)}`).join("");
      root.append(svg("path", dashed ? { d: path, class: "mark", fill: "none" } : { d: path, fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" }));
      if (dots) for (const [x, value] of points) root.append(svg("circle", { cx: px(x), cy: py(value), r: 5, fill: color, stroke: "var(--chart)", "stroke-width": 2 }));
      const [lx, ly] = points[labelAt ?? points.length - 1];
      const end = before ?? px(lx) > width / 2;
      root.append(svg("text", { class: "label", x: px(lx), y: py(ly) - labelUp, "text-anchor": end ? "end" : "start" }, name));
    }
    const cross = svg("line", { y1: top, y2: height - bottom, stroke: "var(--faded)", visibility: "hidden" });
    root.append(cross);
    const tip = el("div", { className: "tip", hidden: true });
    let at = -1;
    const show = (index) => {
      at = Math.min(Math.max(index, 0), xs.length - 1);
      const x = px(xs[at]);
      cross.setAttribute("x1", x);
      cross.setAttribute("x2", x);
      cross.setAttribute("visibility", "visible");
      tip.hidden = false;
      tip.replaceChildren(...read(xs[at]).flatMap((line) => [line, el("br")]));
      tip.style.left = x < width / 2 ? `${x + 10}px` : "auto";
      tip.style.right = x < width / 2 ? "auto" : `${width - x + 10}px`;
    };
    const hide = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
    root.onpointermove = (event) => {
      const x = event.clientX - root.getBoundingClientRect().left;
      show(xs.reduce((best, _, i) => (Math.abs(px(xs[i]) - x) < Math.abs(px(xs[best]) - x) ? i : best), 0));
    };
    root.onpointerleave = root.onblur = hide;
    root.onfocus = () => { if (root.matches(":focus-visible")) show(Math.max(at, 0)); };
    root.onkeydown = (event) => {
      const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      if (move) { event.preventDefault(); show(at + move); }
      if (event.key === "Escape") hide();
    };
    box.replaceChildren(root, tip);
  };
  paint();
  let width = box.clientWidth;
  new ResizeObserver(() => { if (box.clientWidth !== width) { width = box.clientWidth; paint(); } }).observe(box);
}

const table = (head, rows) => el("table", {},
  el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col" }, h)))),
  el("tbody", {}, ...rows.map(([first, ...rest]) => el("tr", {}, el("th", { scope: "row" }, first), ...rest.map((c) => el("td", {}, c))))));

const INK = { tuned: "#2b50c8", haiku: "#c2410c", sonnet: "#00897b" };
const percent = (v) => `${(100 * v).toFixed(1)}%`;
{
  const { points, claude } = data.curve;
  const xs = points.map((p) => p.examples);
  // Claude's levels are labelled at the left, where the tuned model's line is far below them.
  const level = (name, v, labelUp) => ({ name: `${name}, prompted`, dashed: true, points: [[xs[0], v], [xs.at(-1), v]], labelUp, labelAt: 0, before: false });
  const values = [...points.map((p) => p.item_f1), ...Object.values(claude)];
  const low = Math.floor(Math.min(...values) * 20) / 20;
  const yTicks = Array.from({ length: Math.round((1 - low) / 0.05) + 1 }, (_, i) => low + i * 0.05);
  const higher = claude.sonnet >= claude.haiku ? "sonnet" : "haiku";
  const up = (id) => (id === higher ? 8 : -16);
  chart($("curve"), {
    xs, ticks: xs, yTicks, y: { format: (v) => `${Math.round(100 * v)}%` }, xLabel: "Receipts used for training",
    title: `Line items read right by the tuned model: ${points.map((p) => `${percent(p.item_f1)} with ${p.examples} receipts`).join(", ")}.`,
    lines: [level("Haiku", claude.haiku, up("haiku")), level("Sonnet", claude.sonnet, up("sonnet")),
      { name: "Small model, tuned", color: INK.tuned, dots: true, labelAt: 1, labelUp: -24, points: points.map((p) => [p.examples, p.item_f1]) }],
    read: (x) => [`${x} receipts`, `Tuned: ${percent(points.find((p) => p.examples === x).item_f1)}`, `Haiku: ${percent(claude.haiku)}`, `Sonnet: ${percent(claude.sonnet)}`],
  });
  $("curve-table").append(table(["Trained on", "Line items (F1)", "Whole receipt"], points.map((p) => [`${p.examples} receipts`, percent(p.item_f1), percent(p.exact)])));
}
{
  const { month, volume, claude, capacity } = data.cost;
  const xs = [1e3, 2e3, 5e3, 1e4, 2e4, volume, 1e5, 2e5, 5e5, 1e6];
  const money = (v) => `$${v < 10 ? v.toFixed(2) : number(Math.round(v))}`;
  const bill = (id, x) => (claude[id] * x) / 1000;
  const when = (id) => number(Math.round((1000 * month) / claude[id] / 1000) * 1000);
  $("cost-text").textContent = `One small GPU rented all month costs ${money(month)}, busy or not. It becomes cheaper than Claude Sonnet above about ${when("sonnet")} receipts a month, and cheaper than Claude Haiku above about ${when("haiku")}.`;
  chart($("cost"), {
    xs, ticks: [1e3, 1e4, 1e5, 1e6], yTicks: [0.1, 1, 10, 100, 1e3, 1e4], y: { log: true, format: (v) => (v < 1 ? "$0.10" : `$${number(v)}`) },
    xLabel: "Receipts a month (each step is ten times more)",
    title: `Monthly cost by number of receipts. At ${number(volume)} a month: GPU ${money(month)}, Haiku ${money(bill("haiku", volume))}, Sonnet ${money(bill("sonnet", volume))}.`,
    lines: [
      { name: "Own GPU, always on", color: INK.tuned, points: xs.map((x) => [x, month]), labelAt: 0 },
      { name: "Claude Sonnet", color: INK.sonnet, points: xs.map((x) => [x, bill("sonnet", x)]), labelAt: 8, labelUp: 10, before: true },
      { name: "Claude Haiku", color: INK.haiku, points: xs.map((x) => [x, bill("haiku", x)]), labelAt: 5, labelUp: -20, before: false },
    ],
    read: (x) => [`${number(x)} a month`, `GPU: ${money(month)}${x > capacity ? " (needs more than one)" : ""}`, `Sonnet: ${money(bill("sonnet", x))}`, `Haiku: ${money(bill("haiku", x))}`],
  });
  $("cost-table").append(table(["Receipts a month", "Own GPU", "Sonnet", "Haiku"], xs.map((x) => [number(x), money(month), money(bill("sonnet", x)), money(bill("haiku", x))])));
}
