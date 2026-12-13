// The sensitivity curve: an estimate that is a single number at Γ = 1 and opens into a band as Γ grows.
// Horizontal reference lines carry the comparison (old policy, true value); vertical ones mark the Γ of interest.
import { num, s } from "../lib/dom.js";
import { INK_3, SERIES, axisLabel, figure, linear, mount, niceTicks, pointer, root, tickText, tooltip } from "./base.js";

export function bandChart(container, {
  title, subtitle, note, table, x, lower, upper, outerLower, outerUpper, hlines = [], vlines = [],
  xLabel = "", yLabel = "", format = (v) => num(v, 3), color = SERIES[0], bandLabel = "Bound", outerLabel = "With 95% interval",
}) {
  const legend = [
    { label: bandLabel, color, mark: "band", opacity: 0.35 },
    ...(outerLower ? [{ label: outerLabel, color, mark: "band", opacity: 0.14 }] : []),
    ...hlines.map((line) => ({ label: line.label, color: line.color, mark: line.dash ? "dash" : "line" })),
  ];
  const { canvas } = figure(container, { title, subtitle, note, table, legend });
  const tip = tooltip(canvas);

  mount(canvas, (width) => {
    const narrow = width < 520;
    const margin = { top: vlines.length ? 30 : 14, right: 16, bottom: xLabel ? 50 : 30, left: yLabel ? 68 : 52 };
    const height = narrow ? 270 : 330;
    const svg = root(width, height, title);
    const bottom = height - margin.bottom;

    const all = [...lower, ...upper, ...(outerLower || []), ...(outerUpper || []), ...hlines.map((l) => l.value)];
    const yAxis = niceTicks(Math.min(...all), Math.max(...all), 5);
    const xAxis = niceTicks(x[0], x[x.length - 1], narrow ? 4 : 6);
    const xs = linear(x[0], x[x.length - 1], margin.left, width - margin.right);
    const y = linear(yAxis.min, yAxis.max, bottom, margin.top);

    for (const tick of yAxis.ticks) {
      const py = Math.round(y(tick)) + 0.5;
      svg.append(s("line", { class: "c-grid", x1: margin.left, x2: width - margin.right, y1: py, y2: py }));
      svg.append(s("text", { class: "c-tick", x: margin.left - 8, y: py + 4, "text-anchor": "end" }, tickText(tick, yAxis.step)));
    }
    for (const tick of xAxis.ticks) {
      if (tick < x[0] - 1e-9 || tick > x[x.length - 1] + 1e-9) continue;
      svg.append(s("text", { class: "c-tick", x: xs(tick), y: bottom + 18, "text-anchor": "middle" }, tickText(tick, xAxis.step)));
    }
    svg.append(s("line", { class: "c-axis", x1: margin.left, x2: width - margin.right, y1: bottom + 0.5, y2: bottom + 0.5 }));
    if (xLabel) svg.append(axisLabel(xLabel, (margin.left + width - margin.right) / 2, bottom + 40));
    if (yLabel) svg.append(axisLabel(yLabel, 13, (margin.top + bottom) / 2, "middle", true));

    const area = (lo, hi) => {
      const forward = x.map((v, i) => `${i ? "L" : "M"}${xs(v).toFixed(1)} ${y(hi[i]).toFixed(1)}`).join("");
      const back = x.map((v, i) => `L${xs(v).toFixed(1)} ${y(lo[i]).toFixed(1)}`).reverse().join("");
      return forward + back + "Z";
    };
    const line = (values) => x.map((v, i) => `${i ? "L" : "M"}${xs(v).toFixed(1)} ${y(values[i]).toFixed(1)}`).join("");
    if (outerLower) svg.append(s("path", { d: area(outerLower, outerUpper), fill: color, opacity: 0.14 }));
    svg.append(s("path", { d: area(lower, upper), fill: color, opacity: 0.3 }));
    svg.append(s("path", { class: "c-line", d: line(lower), stroke: color }));
    svg.append(s("path", { class: "c-line", d: line(upper), stroke: color }));

    for (const hl of hlines) {
      const py = y(hl.value);
      svg.append(s("line", { x1: margin.left, x2: width - margin.right, y1: py, y2: py, stroke: hl.color, "stroke-width": 2,
        "stroke-dasharray": hl.dash ? "5 4" : null }));
    }
    vlines.forEach((vl, i) => {
      if (vl.x < x[0] || vl.x > x[x.length - 1]) return;
      const px = xs(vl.x);
      svg.append(s("line", { x1: px, x2: px, y1: margin.top - 4, y2: bottom, stroke: INK_3, "stroke-width": 1.5, "stroke-dasharray": "2 3" }));
      const anchor = px > width - margin.right - 110 ? "end" : px < margin.left + 60 ? "start" : "middle";
      svg.append(s("text", { class: "c-reflabel-2", x: px, y: margin.top - 10 - (i % 2) * 0, "text-anchor": anchor }, vl.label));
    });

    const cross = s("line", { class: "c-cross", y1: margin.top, y2: bottom, visibility: "hidden" });
    svg.append(cross);
    const nearest = (px) => {
      const target = xs.invert(px);
      let best = 0;
      for (let i = 1; i < x.length; i += 1) if (Math.abs(x[i] - target) < Math.abs(x[best] - target)) best = i;
      return best;
    };
    const openAt = (i, py) => {
      cross.setAttribute("x1", xs(x[i]));
      cross.setAttribute("x2", xs(x[i]));
      cross.setAttribute("visibility", "visible");
      tip.show(xs(x[i]), py, `Γ = ${num(x[i], 2)}`, [
        { label: "Lowest value consistent with Γ", value: format(lower[i]) },
        { label: "Highest value consistent with Γ", value: format(upper[i]) },
        ...(outerLower ? [{ label: outerLabel, value: `${format(outerLower[i])} to ${format(outerUpper[i])}` }] : []),
        ...hlines.map((hl) => ({ label: hl.label, color: hl.color, value: format(hl.value) })),
      ]);
    };
    const hit = s("rect", { class: "c-hit", x: margin.left, y: margin.top, width: width - margin.left - margin.right,
      height: bottom - margin.top, tabindex: 0, role: "img",
      "aria-label": `${title}. At Γ ${num(x[x.length - 1], 2)} the estimate could lie anywhere from ${format(lower[lower.length - 1])} to ${format(upper[upper.length - 1])}. Use the left and right arrow keys to move along Γ.` });
    let focused = 0;
    hit.addEventListener("pointermove", (event) => { const [px, py] = pointer(canvas, event); openAt(nearest(px), py); });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); tip.hide(); });
    hit.addEventListener("focus", () => openAt(focused, margin.top + 40));
    hit.addEventListener("blur", () => { cross.setAttribute("visibility", "hidden"); tip.hide(); });
    hit.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      event.preventDefault();
      focused = Math.max(0, Math.min(x.length - 1, focused + (event.key === "ArrowRight" ? 1 : -1)));
      openAt(focused, margin.top + 40);
    });
    svg.append(hit);
    return svg;
  });
}
