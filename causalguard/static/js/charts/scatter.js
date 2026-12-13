// One dot per evaluation: effective sample size against how far the estimate missed.
// The three flag levels are shown by colour and by shape, and listed in a legend.
import { pct, s } from "../lib/dom.js";
import { axisLabel, figure, linear, mount, niceTicks, pointer, root, shape, tickText, tooltip } from "./base.js";

const LOG_TICKS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1];

export function scatterChart(container, {
  title, subtitle, note, table, points, groups, xLabel = "", yLabel = "", hline = null,
  describe = () => [], yCap = null,
}) {
  const legend = groups.map((g) => ({ label: g.label, color: g.color, mark: "shape", shape: g.shape }));
  if (hline) legend.push({ label: hline.label, mark: "dash" });
  const { canvas } = figure(container, { title, subtitle, note, table, legend });
  const tip = tooltip(canvas);
  const byKey = Object.fromEntries(groups.map((g) => [g.key, g]));

  mount(canvas, (width) => {
    const narrow = width < 520;
    const margin = { top: 14, right: 16, bottom: 50, left: yLabel ? 70 : 56 };
    const height = narrow ? 280 : 340;
    const svg = root(width, height, title);
    const bottom = height - margin.bottom;

    const minX = Math.max(0.0005, Math.min(...points.map((p) => p.x)));
    const lowTick = [...LOG_TICKS].reverse().find((t) => t <= minX) || LOG_TICKS[0];
    const lx = (v) => Math.log10(Math.max(v, lowTick));
    const xs = linear(lx(lowTick), 0, margin.left, width - margin.right);
    const top = Math.max(...points.map((p) => p.y), hline ? hline.value * 1.3 : 0);
    const cap = yCap !== null ? Math.min(top, yCap) : top;
    const yAxis = niceTicks(0, cap, 5);
    const y = linear(0, yAxis.max, bottom, margin.top);

    for (const tick of yAxis.ticks) {
      const py = Math.round(y(tick)) + 0.5;
      svg.append(s("line", { class: tick === 0 ? "c-axis" : "c-grid", x1: margin.left, x2: width - margin.right, y1: py, y2: py }));
      svg.append(s("text", { class: "c-tick", x: margin.left - 8, y: py + 4, "text-anchor": "end" },
        tickText(tick, yAxis.step, { percent: true })));
    }
    for (const tick of LOG_TICKS) {
      if (tick < lowTick) continue;
      const px = Math.round(xs(lx(tick))) + 0.5;
      svg.append(s("line", { class: "c-grid", x1: px, x2: px, y1: margin.top, y2: bottom }));
      svg.append(s("text", { class: "c-tick", x: px, y: bottom + 18, "text-anchor": "middle" }, pct(tick, tick < 0.01 ? 1 : 0)));
    }
    if (xLabel) svg.append(axisLabel(xLabel, (margin.left + width - margin.right) / 2, bottom + 40));
    if (yLabel) svg.append(axisLabel(yLabel, 13, (margin.top + bottom) / 2, "middle", true));
    if (hline) {
      const py = y(hline.value);
      svg.append(s("line", { class: "c-ref", x1: margin.left, x2: width - margin.right, y1: py, y2: py }));
    }

    const placed = points.map((p) => {
      const clipped = p.y > yAxis.max;
      return { p, px: xs(lx(p.x)), py: y(Math.min(p.y, yAxis.max)), clipped };
    });
    for (const item of placed) {
      const g = byKey[item.p.group];
      svg.append(shape(g.shape, item.px, item.py, 4.5, g.color, { "data-mark": "", opacity: 0.9 }));
    }

    // Nearest-point lookup: the pointer only has to be close, not on the dot.
    const ring = s("circle", { r: 8, fill: "none", stroke: "currentColor", "stroke-width": 1.5, visibility: "hidden" });
    svg.append(ring);
    let focused = 0;
    const openAt = (item) => {
      ring.setAttribute("cx", item.px);
      ring.setAttribute("cy", item.py);
      ring.setAttribute("visibility", "visible");
      tip.show(item.px, item.py, item.p.label, describe(item.p));
    };
    const close = () => { ring.setAttribute("visibility", "hidden"); tip.hide(); };
    const hit = s("rect", { class: "c-hit", x: margin.left, y: margin.top, width: width - margin.left - margin.right,
      height: bottom - margin.top, tabindex: 0, role: "img",
      "aria-label": `${title}. ${points.length} evaluations. Use the left and right arrow keys to step through them, or open the table.` });
    hit.addEventListener("pointermove", (event) => {
      const [px, py] = pointer(canvas, event);
      let best = null;
      let bestDistance = 30 * 30;
      for (const item of placed) {
        const d = (item.px - px) ** 2 + (item.py - py) ** 2;
        if (d < bestDistance) { best = item; bestDistance = d; }
      }
      if (best) openAt(best); else close();
    });
    hit.addEventListener("pointerleave", close);
    hit.addEventListener("focus", () => openAt(placed[focused]));
    hit.addEventListener("blur", close);
    hit.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      event.preventDefault();
      focused = (focused + (event.key === "ArrowRight" ? 1 : placed.length - 1)) % placed.length;
      openAt(placed[focused]);
    });
    svg.append(hit);
    return svg;
  });
}
