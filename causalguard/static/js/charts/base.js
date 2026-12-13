// Shared chart plumbing: scales, ticks, the figure frame (title, legend, table view) and tooltips.
// Charts are plain SVG drawn at the container's pixel width and redrawn when it changes.
import { clear, h, s } from "../lib/dom.js";

/** Resolve a design token to its value, so SVG attributes never depend on var() support. */
export function token(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export const SERIES = [1, 2, 3, 4, 5, 6].map((i) => token(`--series-${i}`));
export const INK = token("--ink");
export const INK_3 = token("--ink-3");
export const SURFACE = token("--surface");
export const MARKER_SOFT = token("--marker-soft");

// Each estimator keeps its colour everywhere, whatever else is on the chart.
export const ESTIMATOR_COLOR = {
  naive: SERIES[0], dm: SERIES[1], ipw: SERIES[2], snipw: SERIES[3], dr: SERIES[4], dros: SERIES[5],
};

export const STATUS_COLOR = { reliable: token("--good"), caution: token("--warn"), unreliable: token("--bad") };

export function linear(d0, d1, r0, r1) {
  const span = d1 - d0 || 1;
  const scale = (v) => r0 + ((v - d0) / span) * (r1 - r0);
  scale.invert = (p) => d0 + ((p - r0) / (r1 - r0)) * span;
  return scale;
}

/** Round tick values that cover [min, max]. */
export function niceTicks(min, max, target = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max)) { min = 0; max = 1; }
  if (min === max) {
    const bump = Math.abs(min) * 0.1 || 0.1;
    min -= bump; max += bump;
  }
  const raw = (max - min) / Math.max(1, target);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / magnitude;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * magnitude;
  const start = Math.floor(min / step + 1e-9) * step;
  const end = Math.ceil(max / step - 1e-9) * step;
  const ticks = [];
  for (let v = start; v <= end + step * 1e-6; v += step) ticks.push(Number(v.toPrecision(12)));
  return { ticks, step, min: ticks[0], max: ticks[ticks.length - 1] };
}

export function decimals(step) {
  return Math.min(6, Math.max(0, -Math.floor(Math.log10(step) + 1e-9)));
}

export function tickText(value, step, { percent = false } = {}) {
  const minus = "−";
  if (percent) {
    const d = Math.max(0, decimals(step) - 2);
    const text = Math.abs(value * 100).toFixed(d) + "%";
    return (value < 0 && Number(Math.abs(value * 100).toFixed(d)) !== 0 ? minus : "") + text;
  }
  const text = Math.abs(value).toFixed(decimals(step));
  return (value < 0 && Number(text) !== 0 ? minus : "") + text;
}

function legendKey(item) {
  const key = s("svg", { viewBox: "0 0 20 12", "aria-hidden": "true" });
  const color = item.color || INK;
  if (item.mark === "dash") {
    key.append(s("line", { x1: 0, y1: 6, x2: 20, y2: 6, stroke: color, "stroke-width": 2, "stroke-dasharray": "5 4" }));
  } else if (item.mark === "band") {
    key.append(s("rect", { x: 0, y: 1, width: 20, height: 10, fill: color, opacity: item.opacity || 0.2, rx: 2 }));
  } else if (item.mark === "bar") {
    key.append(s("rect", { x: 4, y: 0, width: 10, height: 12, fill: color, rx: 2 }));
  } else if (item.mark === "dot") {
    key.append(s("circle", { cx: 10, cy: 6, r: 4.5, fill: color }));
  } else if (item.mark === "shape") {
    key.append(shape(item.shape, 10, 6, 5, color));
  } else if (item.mark === "interval") {
    key.append(s("line", { x1: 1, y1: 6, x2: 19, y2: 6, stroke: color, "stroke-width": 2, "stroke-linecap": "round" }),
      s("circle", { cx: 10, cy: 6, r: 4, fill: color, stroke: SURFACE, "stroke-width": 1.5 }));
  } else {
    key.append(s("line", { x1: 0, y1: 6, x2: 20, y2: 6, stroke: color, "stroke-width": 2, "stroke-linecap": "round" }));
  }
  return key;
}

/** A marker in one of three shapes, so identity never rests on colour alone. */
export function shape(kind, x, y, r, fill, extra = {}) {
  const base = { fill, stroke: SURFACE, "stroke-width": 1.5, ...extra };
  if (kind === "triangle") {
    return s("path", { d: `M${x} ${y - r * 1.15}L${x + r * 1.1} ${y + r * 0.85}H${x - r * 1.1}Z`, ...base });
  }
  if (kind === "square") return s("rect", { x: x - r * 0.9, y: y - r * 0.9, width: r * 1.8, height: r * 1.8, ...base });
  return s("circle", { cx: x, cy: y, r, ...base });
}

let figureCount = 0;

/**
 * Build the frame around a chart.
 * table: { caption, columns: [..], rows: [[..]] } adds a "Show as table" toggle, the non-visual twin.
 */
export function figure(container, { title, subtitle, legend = [], note, table } = {}) {
  figureCount += 1;
  const id = `chart-${figureCount}`;
  const canvas = h("div", { class: "chart__canvas" });
  const head = h("div", { class: "chart__head" });
  const heading = h("div", {});
  if (title) heading.append(h("figcaption", { class: "chart__title", id: `${id}-title` }, title));
  if (subtitle) heading.append(h("p", { class: "chart__subtitle" }, subtitle));
  head.append(heading);

  let tableWrap = null;
  if (table) {
    tableWrap = h("div", { class: "chart__table table-scroll", id: `${id}-table`, hidden: true }, buildTable(table));
    const toggle = h("button", { type: "button", class: "btn btn--small btn--quiet", "aria-expanded": "false",
      "aria-controls": `${id}-table` }, "Show as table");
    toggle.addEventListener("click", () => {
      const open = tableWrap.hidden;
      tableWrap.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
      toggle.textContent = open ? "Hide table" : "Show as table";
    });
    head.append(toggle);
  }

  const fig = h("figure", { class: "chart", "aria-labelledby": title ? `${id}-title` : null }, head);
  if (legend.length) {
    fig.append(h("ul", { class: "chart__legend" }, legend.map((item) => h("li", {}, legendKey(item), item.label))));
  }
  fig.append(canvas);
  if (note) fig.append(h("p", { class: "chart__note" }, note));
  if (tableWrap) fig.append(tableWrap);
  container.append(fig);
  return { fig, canvas };
}

export function buildTable({ caption, columns, rows }) {
  const table = h("table", { class: "table" });
  if (caption) table.append(h("caption", { class: "visually-hidden" }, caption));
  table.append(h("thead", {}, h("tr", {}, columns.map((c, i) => h("th", { scope: "col", class: i ? "num" : null }, c)))));
  table.append(h("tbody", {}, rows.map((row) => h("tr", {}, row.map((cell, i) =>
    i === 0 ? h("th", { scope: "row" }, cell) : h("td", { class: "num" }, cell))))));
  return table;
}

/** Draw now and again whenever the container's width changes. */
export function mount(canvas, draw) {
  let width = 0;
  let frame = 0;
  const render = () => {
    const next = Math.max(260, Math.floor(canvas.clientWidth || 0));
    if (next === width) return;
    width = next;
    canvas.querySelectorAll(":scope > svg").forEach((node) => node.remove());
    const svg = draw(width);
    if (svg) canvas.prepend(svg);
  };
  if ("ResizeObserver" in window) {
    new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(render);
    }).observe(canvas);
  }
  render();
}

export function root(width, height, label) {
  return s("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "group", "aria-label": label || null });
}

/** One tooltip per chart. Coordinates are in the canvas's own pixels. */
export function tooltip(canvas) {
  const tip = h("div", { class: "chart-tip", hidden: true });
  canvas.append(tip);
  return {
    show(x, y, title, rows = []) {
      clear(tip);
      if (title) tip.append(h("div", { class: "chart-tip__title" }, title));
      for (const row of rows) {
        const label = h("span", {});
        if (row.color) {
          const key = h("i", { class: "chart-tip__key" });
          key.style.background = row.color;
          label.append(key);
        }
        label.append(row.label);
        tip.append(h("div", { class: "chart-tip__row" }, label, h("strong", {}, row.value)));
      }
      tip.hidden = false;
      const cw = canvas.clientWidth;
      const tw = tip.offsetWidth;
      const th = tip.offsetHeight;
      let left = x + 14;
      if (left + tw > cw) left = x - tw - 14;
      left = Math.max(0, Math.min(left, Math.max(0, cw - tw)));
      let top = y - th - 12;
      if (top < -8) top = y + 16;
      tip.style.left = `${left}px`;
      tip.style.top = `${top}px`;
    },
    hide() { tip.hidden = true; },
  };
}

/** Pointer position inside the canvas. */
export function pointer(canvas, event) {
  const box = canvas.getBoundingClientRect();
  return [event.clientX - box.left, event.clientY - box.top];
}

/** Wire hover and keyboard focus on a mark to the tooltip. */
export function interactive(node, canvas, tip, describe, anchor) {
  const open = (x, y) => {
    const { title, rows } = describe();
    tip.show(x, y, title, rows);
  };
  node.addEventListener("pointermove", (event) => open(...pointer(canvas, event)));
  node.addEventListener("pointerleave", () => tip.hide());
  node.addEventListener("focus", () => open(...anchor()));
  node.addEventListener("blur", () => tip.hide());
}

export function axisLabel(text, x, y, anchor = "middle", rotate = false) {
  const node = s("text", { class: "c-label", x, y, "text-anchor": anchor }, text);
  if (rotate) node.setAttribute("transform", `rotate(-90 ${x} ${y})`);
  return node;
}
