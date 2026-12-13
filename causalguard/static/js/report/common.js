// Pieces every report shares: the flag, yes/no marks, tables, the overlap gate and the settings list.
import { h, icon, int, num, pct } from "../lib/dom.js";
import { SERIES } from "../charts/base.js";
import { columnChart } from "../charts/bars.js";

export function flagBadge(flag) {
  return h("span", { class: `flag flag--${flag.level}` }, icon("flag"), flag.label);
}

export const FLAG_LABEL = { reliable: "Reliable", caution: "Caution", unreliable: "Unreliable" };

export function flagFromLevel(level) {
  return flagBadge({ level, label: FLAG_LABEL[level] });
}

/** A yes/no answer that never relies on colour alone. */
export function yesNo(value, yes = "Yes", no = "No") {
  if (value === null || value === undefined) return h("span", { class: "mark mark--na" }, "n/a");
  return h("span", { class: `mark mark--${value ? "yes" : "no"}` }, icon(value ? "check" : "cross"), value ? yes : no);
}

export function section(title, note, ...children) {
  const node = h("section", { class: "panel report__section" }, h("h3", { class: "panel__title" }, title));
  if (note) node.append(h("p", { class: "panel__note" }, note));
  node.append(...children.flat().filter(Boolean));
  return node;
}

export function table(columns, rows, { caption, rowClass, names = false } = {}) {
  const node = h("table", { class: names ? "table table--names" : "table" });
  if (caption) node.append(h("caption", { class: "visually-hidden" }, caption));
  node.append(h("thead", {}, h("tr", {}, columns.map((c) =>
    h("th", { scope: "col", class: c.numeric ? "num" : null }, c.label, c.sub ? h("span", { class: "sub" }, c.sub) : null)))));
  node.append(h("tbody", {}, rows.map((row, r) => h("tr", { class: rowClass ? rowClass(row, r) : null },
    columns.map((c, i) => {
      const content = c.cell(row, r);
      return i === 0 ? h("th", { scope: "row" }, content) : h("td", { class: c.numeric ? "num" : null }, content);
    })))));
  return h("div", { class: "table-scroll" }, node);
}

export function stats(items) {
  return h("div", { class: "stats" }, items.filter(Boolean).map((item) => h("div", { class: "stat" },
    h("div", { class: "stat__label" }, item.label),
    h("div", { class: "stat__value" }, item.value),
    item.note ? h("div", { class: "stat__note" }, item.note) : null)));
}

export function verdict(headline, paragraphs = []) {
  return h("section", { class: "verdict panel" },
    h("h2", { class: "verdict__headline" }, h("span", { class: "marked" }, headline)),
    paragraphs.filter(Boolean).map((p) => h("p", { class: "verdict__text" }, p)));
}

/** Stage 2 of the pipeline: can the logs support this estimate at all? */
export function gate(d, { note } = {}) {
  const histogram = h("div", {});
  const body = section("Data quality and overlap gate",
    note || "Checked before any estimate is read. Diagnostics inform reliability; they do not guarantee validity.",
    h("div", { class: "gate__flag" }, flagBadge(d.flag),
      h("ul", { class: "gate__reasons" }, d.flag.reasons.map((reason) => h("li", {}, reason)))),
    stats([
      { label: "Effective sample size", value: int(d.ess), note: `${pct(d.ess_ratio)} of ${int(d.n)} logged rounds` },
      d.predicted_relative_se === null || d.predicted_relative_se === undefined ? null : {
        label: "Predicted standard error", value: pct(d.predicted_relative_se),
        // Runs saved before IPW's own number was stored show the first one only.
        note: d.predicted_relative_se_ipw === null || d.predicted_relative_se_ipw === undefined
          ? "of the value, for SNIPW and DR"
          : `of the value, for SNIPW and DR; IPW ${pct(d.predicted_relative_se_ipw)}`,
      },
      { label: "Largest weight", value: num(d.max_weight, 1), note: `99th percentile ${num(d.weight_quantiles.p99, 1)}` },
      { label: "Weights clipped", value: pct(d.clipped_share, 2), note: d.clip ? `above ${num(d.clip, 0)}` : "no clipping" },
      { label: "Mean weight", value: num(d.mean_weight, 3), note: "should be close to 1" },
      d.unsupported_mass === null || d.unsupported_mass === undefined ? null : {
        label: "Unsupported choices", value: pct(d.unsupported_mass, 2),
        note: d.support_basis === "logging_distribution" ? "new policy's mass on actions logged under 0.1%" : "new policy's mass on unseen items",
      },
      { label: "Smallest propensity", value: num(d.pscore_min, 4), note: `${pct(d.pscore_below_1pct_share)} of rounds under 0.01` },
    ]),
    histogram);
  columnChart(histogram, {
    title: "Where the importance weights sit",
    subtitle: "A healthy log has most rounds, and most of the weight, near 1.",
    categories: d.histogram.map((b) => b.label),
    series: [
      { label: "Share of logged rounds", color: SERIES[0], values: d.histogram.map((b) => b.share_of_rounds) },
      { label: "Share of total weight", color: SERIES[1], values: d.histogram.map((b) => b.share_of_weight) },
    ],
    xLabel: "Importance weight",
    format: (v) => pct(v, 1),
    table: {
      caption: "Distribution of importance weights",
      columns: ["Weight", "Share of rounds", "Share of total weight"],
      rows: d.histogram.map((b) => [b.label, pct(b.share_of_rounds, 1), pct(b.share_of_weight, 1)]),
    },
  });
  return body;
}

export function settingsList(run) {
  const items = (run.settings || []).flatMap((item) => [h("dt", {}, item.label), h("dd", {}, item.value)]);
  if (!items.length) return null;
  return h("details", { class: "group report__settings" },
    h("summary", {}, "Settings used for this run"),
    h("div", { class: "group__body" }, h("dl", { class: "deflist" }, items)));
}

export function intervalText(row, digits = 3, formatter = num) {
  if (row.low === null || row.low === undefined) return "n/a";
  return `${formatter(row.low, digits)} to ${formatter(row.high, digits)}`;
}

export function levelText(level) {
  return `${Math.round((level || 0.95) * 100)}%`;
}
