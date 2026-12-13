// Estimates as dots with interval bars, one row per estimator, against one or two reference lines.
// Rows are named on the axis, so every row wears the same colour; a row whose interval misses the
// reference is marked with the highlighter instead.
import { num, s } from "../lib/dom.js";
import { MARKER_SOFT, SERIES, axisLabel, figure, interactive, linear, mount, niceTicks, root, tickText, tooltip } from "./base.js";

export function intervalChart(container, {
  title, subtitle, note, table, rows, references = [], xLabel = "", includeZero = false,
  format = (v) => num(v, 3), percent = false, color = SERIES[0],
}) {
  const { canvas } = figure(container, { title, subtitle, note, table });
  const tip = tooltip(canvas);

  mount(canvas, (width) => {
    const narrow = width < 520;
    const labelWidth = narrow ? 0 : Math.min(210, Math.max(130, width * 0.27));
    const margin = { top: 26 + 16 * Math.max(0, references.length - 1), right: 14, bottom: xLabel ? 50 : 30,
      left: labelWidth + 10 };
    const rowHeight = narrow ? 48 : 36;
    const plotHeight = rows.length * rowHeight;
    const height = margin.top + plotHeight + margin.bottom;
    const svg = root(width, height, title);

    const values = [];
    for (const r of rows) for (const v of [r.value, r.low, r.high]) if (v !== null && v !== undefined) values.push(v);
    for (const ref of references) values.push(ref.value);
    if (includeZero) values.push(0);
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const pad = (hi - lo) * 0.1 || Math.abs(hi) * 0.1 || 0.1;
    const axis = niceTicks(lo - pad, hi + pad, narrow ? 4 : 6);
    const x = linear(axis.min, axis.max, margin.left, width - margin.right);
    const bottom = margin.top + plotHeight;

    for (const tick of axis.ticks) {
      const px = Math.round(x(tick)) + 0.5;
      svg.append(s("line", { class: "c-grid", x1: px, x2: px, y1: margin.top, y2: bottom }));
      svg.append(s("text", { class: "c-tick", x: px, y: bottom + 18, "text-anchor": "middle" },
        tickText(tick, axis.step, { percent })));
    }
    svg.append(s("line", { class: "c-axis", x1: margin.left, x2: width - margin.right, y1: bottom + 0.5, y2: bottom + 0.5 }));
    if (xLabel) svg.append(axisLabel(xLabel, (margin.left + width - margin.right) / 2, bottom + 40));

    rows.forEach((row, i) => {
      const top = margin.top + i * rowHeight;
      const cy = top + (narrow ? 33 : rowHeight / 2);
      if (row.flagged) {
        svg.append(s("rect", { x: narrow ? 0 : 0, y: top + 2, width, height: rowHeight - 4, fill: MARKER_SOFT, rx: 2 }));
      }
      svg.append(narrow
        ? s("text", { class: "c-rowlabel", x: margin.left, y: top + 16 }, row.label)
        : s("text", { class: "c-rowlabel", x: margin.left - 14, y: cy + 4.5, "text-anchor": "end" }, row.label));
      const mark = s("g", { "data-mark": "" });
      if (row.low !== null && row.low !== undefined) {
        mark.append(s("line", { class: "c-whisker", x1: x(row.low), x2: x(row.high), y1: cy, y2: cy, stroke: color }));
      }
      mark.append(s("circle", { class: "c-dot", cx: x(row.value), cy, r: 5.5, fill: color }));
      svg.append(mark);
    });

    references.forEach((ref, i) => {
      const px = x(ref.value);
      const secondary = i > 0;
      if (narrow) {
        // Row names sit above their marks on small screens; keep the line off the text.
        rows.forEach((_, r) => {
          const top = margin.top + r * rowHeight;
          svg.append(s("line", { class: secondary ? "c-ref-2" : "c-ref", x1: px, x2: px, y1: top + 22, y2: top + rowHeight }));
        });
      } else {
        svg.append(s("line", { class: secondary ? "c-ref-2" : "c-ref", x1: px, x2: px, y1: margin.top - 4, y2: bottom }));
      }
      const anchor = px < margin.left + 90 ? "start" : px > width - margin.right - 90 ? "end" : "middle";
      svg.append(s("text", { class: secondary ? "c-reflabel-2" : "c-reflabel", x: px, y: margin.top - 10 - 16 * (references.length - 1 - i),
        "text-anchor": anchor }, `${ref.label} ${format(ref.value)}`));
    });

    // Hit areas go on last so they sit above everything, one generous band per row.
    rows.forEach((row, i) => {
      const top = margin.top + i * rowHeight;
      const cy = top + (narrow ? 33 : rowHeight / 2);
      const hasInterval = row.low !== null && row.low !== undefined;
      const spoken = `${row.label}: ${format(row.value)}` +
        (hasInterval ? `, interval ${format(row.low)} to ${format(row.high)}` : "") + (row.flagged ? `. ${row.flagText || ""}` : "");
      const hit = s("rect", { class: "c-hit", x: 0, y: top, width, height: rowHeight, tabindex: 0, role: "img", "aria-label": spoken });
      interactive(hit, canvas, tip, () => ({
        title: row.label,
        rows: [
          { label: row.valueLabel || "Estimate", value: format(row.value) },
          ...(hasInterval ? [{ label: row.intervalLabel || "Interval", value: `${format(row.low)} to ${format(row.high)}` }] : []),
          ...(row.extra || []),
        ],
      }), () => [x(row.value), cy]);
      svg.append(hit);
    });
    return svg;
  });
}
