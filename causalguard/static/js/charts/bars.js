// Ranked horizontal bars for comparing one quantity across named rows (one hue: the rows are named),
// and grouped columns for two measures over the same bins.
import { num, s } from "../lib/dom.js";
import { SERIES, axisLabel, figure, interactive, linear, mount, niceTicks, root, tickText, tooltip } from "./base.js";

function roundedRight(x, y, w, hgt, r) {
  const rr = Math.min(r, Math.abs(w), hgt / 2);
  if (w >= 0) return `M${x} ${y}H${x + w - rr}Q${x + w} ${y} ${x + w} ${y + rr}V${y + hgt - rr}Q${x + w} ${y + hgt} ${x + w - rr} ${y + hgt}H${x}Z`;
  return `M${x} ${y}H${x + w + rr}Q${x + w} ${y} ${x + w} ${y + rr}V${y + hgt - rr}Q${x + w} ${y + hgt} ${x + w + rr} ${y + hgt}H${x}Z`;
}

function roundedTop(x, y, w, hgt, r) {
  const rr = Math.min(r, w / 2, hgt);
  return `M${x} ${y + hgt}V${y + rr}Q${x} ${y} ${x + rr} ${y}H${x + w - rr}Q${x + w} ${y} ${x + w} ${y + rr}V${y + hgt}Z`;
}

export function barChart(container, {
  title, subtitle, note, table, items, xLabel = "", format = (v) => num(v, 3), percent = false,
  reference = null, color = SERIES[0], max = null,
}) {
  const { canvas } = figure(container, { title, subtitle, note, table });
  const tip = tooltip(canvas);

  mount(canvas, (width) => {
    const narrow = width < 520;
    const labelWidth = narrow ? 0 : Math.min(210, Math.max(130, width * 0.27));
    const margin = { top: reference ? 24 : 8, right: 64, bottom: xLabel ? 50 : 30, left: labelWidth + 10 };
    const rowHeight = narrow ? 46 : 34;
    const plotHeight = items.length * rowHeight;
    const height = margin.top + plotHeight + margin.bottom;
    const svg = root(width, height, title);
    const bottom = margin.top + plotHeight;

    const present = items.filter((item) => item.value !== null && item.value !== undefined);
    const top = Math.max(...present.map((item) => item.value), reference ? reference.value : 0, 0);
    const low = Math.min(...present.map((item) => item.value), 0);
    const axis = niceTicks(low, max !== null ? max : top * 1.02 || 1, narrow ? 3 : 5);
    const x = linear(axis.min, axis.max, margin.left, width - margin.right);

    for (const tick of axis.ticks) {
      const px = Math.round(x(tick)) + 0.5;
      svg.append(s("line", { class: tick === 0 ? "c-axis" : "c-grid", x1: px, x2: px, y1: margin.top, y2: bottom }));
      svg.append(s("text", { class: "c-tick", x: px, y: bottom + 18, "text-anchor": "middle" },
        tickText(tick, axis.step, { percent })));
    }
    if (xLabel) svg.append(axisLabel(xLabel, (margin.left + width - margin.right) / 2, bottom + 40));

    if (reference) {
      const px = x(reference.value);
      svg.append(s("line", { class: "c-ref", x1: px, x2: px, y1: margin.top - 4, y2: bottom }));
      svg.append(s("text", { class: "c-reflabel", x: px, y: margin.top - 10, "text-anchor": px > width - 120 ? "end" : "middle" },
        reference.label));
    }

    items.forEach((item, i) => {
      const rowTop = margin.top + i * rowHeight;
      const thickness = 16;
      const y = rowTop + (narrow ? 22 : (rowHeight - thickness) / 2);
      svg.append(narrow
        ? s("text", { class: "c-rowlabel", x: margin.left, y: rowTop + 15 }, item.label)
        : s("text", { class: "c-rowlabel", x: margin.left - 14, y: y + thickness / 2 + 4.5, "text-anchor": "end" }, item.label));
      const missing = item.value === null || item.value === undefined;
      if (!missing) {
        const w = x(item.value) - x(0);
        svg.append(s("path", { "data-mark": "", d: roundedRight(x(0), y, w, thickness, 4), fill: color }));
        svg.append(s("text", { class: "c-value", x: x(Math.max(item.value, 0)) + 7, y: y + thickness / 2 + 4.5 }, format(item.value)));
      } else {
        svg.append(s("text", { class: "c-tick", x: x(0) + 7, y: y + thickness / 2 + 4.5 }, item.missingText || "not applicable"));
      }
      const hit = s("rect", { class: "c-hit", x: 0, y: rowTop, width, height: rowHeight, tabindex: 0, role: "img",
        "aria-label": `${item.label}: ${missing ? "not applicable" : format(item.value)}` });
      interactive(hit, canvas, tip, () => ({
        title: item.label,
        rows: [{ label: item.valueLabel || xLabel || "Value", value: missing ? "n/a" : format(item.value) }, ...(item.extra || [])],
      }), () => [x(missing ? 0 : item.value), y]);
      svg.append(hit);
    });

    return svg;
  });
}

export function columnChart(container, {
  title, subtitle, note, table, categories, series, yLabel = "", xLabel = "", percent = true,
  format = (v) => num(v, 3),
}) {
  const legend = series.map((item) => ({ label: item.label, color: item.color, mark: "bar" }));
  const { canvas } = figure(container, { title, subtitle, note, table, legend: series.length > 1 ? legend : [] });
  const tip = tooltip(canvas);

  mount(canvas, (width) => {
    const margin = { top: 12, right: 10, bottom: xLabel ? 54 : 34, left: yLabel ? 66 : 50 };
    const height = width < 520 ? 230 : 260;
    const svg = root(width, height, title);
    const bottom = height - margin.bottom;
    const top = Math.max(...series.flatMap((item) => item.values), 0.0001);
    const axis = niceTicks(0, top, 4);
    const y = linear(axis.min, axis.max, bottom, margin.top);
    const band = (width - margin.left - margin.right) / categories.length;

    for (const tick of axis.ticks) {
      const py = Math.round(y(tick)) + 0.5;
      svg.append(s("line", { class: tick === 0 ? "c-axis" : "c-grid", x1: margin.left, x2: width - margin.right, y1: py, y2: py }));
      svg.append(s("text", { class: "c-tick", x: margin.left - 8, y: py + 4, "text-anchor": "end" },
        tickText(tick, axis.step, { percent })));
    }
    if (xLabel) svg.append(axisLabel(xLabel, (margin.left + width - margin.right) / 2, bottom + 44));
    if (yLabel) svg.append(axisLabel(yLabel, 13, (margin.top + bottom) / 2, "middle", true));

    const gap = 2;
    const barWidth = Math.min(18, Math.max(4, (band * 0.7 - gap * (series.length - 1)) / series.length));
    const groupWidth = barWidth * series.length + gap * (series.length - 1);
    const sparse = band < 46;
    categories.forEach((label, i) => {
      const x0 = margin.left + i * band;
      const start = x0 + (band - groupWidth) / 2;
      series.forEach((item, j) => {
        const value = item.values[i];
        const hgt = bottom - y(value);
        if (hgt > 0.5) {
          svg.append(s("path", { "data-mark": "", d: roundedTop(start + j * (barWidth + gap), y(value), barWidth, hgt, 3), fill: item.color }));
        }
      });
      if (!sparse || i % 2 === 0) {
        svg.append(s("text", { class: "c-tick", x: x0 + band / 2, y: bottom + 18, "text-anchor": "middle" }, label));
      }
      const hit = s("rect", { class: "c-hit", x: x0, y: margin.top, width: band, height: bottom - margin.top, tabindex: 0,
        role: "img", "aria-label": `${label}: ` + series.map((item) => `${item.label} ${format(item.values[i])}`).join(", ") });
      interactive(hit, canvas, tip, () => ({
        title: label,
        rows: series.map((item) => ({ label: item.label, color: item.color, value: format(item.values[i]) })),
      }), () => [x0 + band / 2, y(Math.max(...series.map((item) => item.values[i])))]);
      svg.append(hit);
    });
    return svg;
  });
}
