// Several series over deployment rounds: lines with a marker per point, a crosshair readout
// that lists every series, and end labels where they do not collide.
import { num, s } from "../lib/dom.js";
import { axisLabel, figure, linear, mount, niceTicks, pointer, root, tickText, tooltip } from "./base.js";

export function lineChart(container, {
  title, subtitle, note, table, x, xLabel = "", yLabel = "", series, format = (v) => num(v, 3),
  percent = false, includeZero = true, xName = "Round",
}) {
  const legend = series.map((item) => ({ label: item.label, color: item.color, mark: item.dash ? "dash" : "line" }));
  const { canvas } = figure(container, { title, subtitle, note, table, legend: series.length > 1 ? legend : [] });
  const tip = tooltip(canvas);

  mount(canvas, (width) => {
    const narrow = width < 520;
    const labelRoom = narrow || series.length < 2 ? 14 : 96;
    const margin = { top: 14, right: labelRoom, bottom: xLabel ? 50 : 30, left: yLabel ? 68 : 52 };
    const height = narrow ? 250 : 300;
    const svg = root(width, height, title);
    const bottom = height - margin.bottom;

    const values = series.flatMap((item) => item.values.filter((v) => v !== null && v !== undefined));
    if (includeZero) values.push(0);
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const pad = (hi - lo) * 0.08 || 0.05;
    const axis = niceTicks(includeZero && lo >= 0 ? 0 : lo - pad, hi + pad, 5);
    const y = linear(axis.min, axis.max, bottom, margin.top);
    const xs = linear(0, Math.max(1, x.length - 1), margin.left + 12, width - margin.right - 12);

    for (const tick of axis.ticks) {
      const py = Math.round(y(tick)) + 0.5;
      svg.append(s("line", { class: tick === 0 ? "c-zero" : "c-grid", x1: margin.left, x2: width - margin.right, y1: py, y2: py }));
      svg.append(s("text", { class: "c-tick", x: margin.left - 8, y: py + 4, "text-anchor": "end" },
        tickText(tick, axis.step, { percent })));
    }
    x.forEach((label, i) => {
      svg.append(s("text", { class: "c-tick", x: xs(i), y: bottom + 18, "text-anchor": "middle" }, String(label)));
    });
    if (xLabel) svg.append(axisLabel(xLabel, (margin.left + width - margin.right) / 2, bottom + 40));
    if (yLabel) svg.append(axisLabel(yLabel, 13, (margin.top + bottom) / 2, "middle", true));

    for (const item of series) {
      const points = item.values.map((v, i) => (v === null || v === undefined ? null : [xs(i), y(v)]));
      const path = points.reduce((d, p, i) => (p ? d + `${d && points[i - 1] ? "L" : "M"}${p[0].toFixed(1)} ${p[1].toFixed(1)}` : d), "");
      svg.append(s("path", { class: "c-line", d: path, stroke: item.color, "stroke-dasharray": item.dash ? "5 4" : null }));
      if (!item.dash) {
        for (const p of points) if (p) svg.append(s("circle", { class: "c-dot", cx: p[0], cy: p[1], r: 4, fill: item.color }));
      }
    }

    // End labels: place from the top down and skip any that would sit on top of another.
    if (labelRoom > 20) {
      const ends = series.map((item) => {
        const last = item.values.length - 1;
        return { item, y: y(item.values[last]) };
      }).filter((e) => Number.isFinite(e.y)).sort((a, b) => a.y - b.y);
      let previous = -Infinity;
      for (const end of ends) {
        if (end.y - previous < 14) continue;
        previous = end.y;
        svg.append(s("text", { class: "c-value", x: xs(x.length - 1) + 12, y: end.y + 4 }, end.item.short || end.item.label));
      }
    }

    const cross = s("line", { class: "c-cross", y1: margin.top, y2: bottom, visibility: "hidden" });
    svg.append(cross);
    const describe = (i) => ({
      title: `${xName} ${x[i]}`,
      rows: series.map((item) => ({ label: item.label, color: item.color, value: format(item.values[i]) })),
    });
    const openAt = (i, py) => {
      cross.setAttribute("x1", xs(i));
      cross.setAttribute("x2", xs(i));
      cross.setAttribute("visibility", "visible");
      const { title: t, rows } = describe(i);
      tip.show(xs(i), py, t, rows);
    };
    const close = () => { cross.setAttribute("visibility", "hidden"); tip.hide(); };

    // One focusable column per x position: the pointer only has to be nearest, never on a line.
    const step = x.length > 1 ? xs(1) - xs(0) : width - margin.left - margin.right;
    x.forEach((label, i) => {
      const column = s("rect", { class: "c-hit", x: xs(i) - step / 2, y: margin.top, width: step, height: bottom - margin.top,
        tabindex: 0, role: "img",
        "aria-label": `${xName} ${label}: ` + series.map((item) => `${item.label} ${format(item.values[i])}`).join(", ") });
      column.addEventListener("pointermove", (event) => openAt(i, pointer(canvas, event)[1]));
      column.addEventListener("pointerleave", close);
      column.addEventListener("focus", () => openAt(i, margin.top + 30));
      column.addEventListener("blur", close);
      svg.append(column);
    });
    return svg;
  });
}
