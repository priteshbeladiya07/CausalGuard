// The real-log report: estimates against the other policy's observed click rate.
import { digitsFor, h, int, num, pct, signed } from "../lib/dom.js";
import { intervalChart } from "../charts/interval.js";
import { flagBadge, gate, intervalText, levelText, section, table, verdict, yesNo } from "./common.js";

function contractList(title, stats, digits) {
  const dropped = Object.entries(stats.dropped || {});
  return h("div", { class: "contract__log" },
    h("h4", {}, title),
    h("dl", { class: "deflist" },
      h("dt", {}, "Rows used"), h("dd", {}, `${int(stats.rows)} of ${int(stats.rows_read)}`),
      dropped.length ? [h("dt", {}, "Rows dropped"), h("dd", {}, dropped.map(([reason, n]) => `${int(n)} ${reason}`).join("; "))] : null,
      h("dt", {}, "Layout"), h("dd", {}, stats.layout === "obd" ? "Open Bandit Dataset columns" : "Contract columns"),
      h("dt", {}, "Items"), h("dd", {}, int(stats.n_actions)),
      h("dt", {}, "Positions"), h("dd", {}, int(stats.n_positions)),
      h("dt", {}, "Context features"), h("dd", {}, int(stats.context_dim)),
      h("dt", {}, "Average reward"), h("dd", {}, num(stats.reward_mean, digits)),
      h("dt", {}, "Propensity range"), h("dd", {}, `${num(stats.pscore_min, 4)} to ${num(stats.pscore_max, 4)}`)));
}

export function renderRealLog(container, run) {
  const result = run.result;
  const level = levelText(result.config.ci_level);
  const observed = result.observed;
  const byKey = Object.fromEntries(result.estimates.map((e) => [e.key, e]));
  const dr = byKey.dr;
  const naive = byKey.naive;
  const digits = digitsFor(dr.value);
  const f = (v) => num(v, digits);
  const labels = result.labels || {};

  // Runs saved before the built-in logs were renamed carry no marker: they are known by the old names.
  const oldDemo = (name) => typeof name === "string" && /^Demo: (bts-like|random) policy \(synthetic\)$/.test(name);
  if (labels.plumbing_test || (labels.plumbing_test === undefined && (oldDemo(labels.logged) || oldDemo(labels.reference)))) {
    container.append(h("p", { class: "notice notice--warn" },
      h("strong", {}, "Format/plumbing test"),
      "This run used a built-in log. Those logs are synthetic files in the Open Bandit column layout, not ZOZO data. " +
      "It shows that files in this layout load and flow through the pipeline; it is not a result about real logs."));
  }

  const paragraphs = [
    h("span", {}, `From ${labels.logged || "the logged data"}, doubly robust estimates that ${result.target.kind === "uniform" ? "a uniform random policy" : "the reference policy"} would earn `,
      h("strong", {}, f(dr.value)), ` per round (${level} interval ${intervalText(dr, digits)}).`),
  ];
  if (observed) {
    paragraphs.push(h("span", {}, `${labels.reference || "The reference log"} shows that policy actually earning `,
      h("strong", {}, f(observed.value)), ` over ${int(observed.n)} rounds. The gap of ${signed(dr.error, digits)} `,
      dr.consistent ? "is within sampling noise." : "is larger than sampling noise explains."));
    paragraphs.push(h("span", {}, "Reading the logged average as the answer would have given ", h("strong", {}, f(naive.value)),
      `, off by ${pct(naive.relative_error, 0)}.`));
  } else {
    paragraphs.push("No reference log was chosen, so there is nothing to check the estimate against.");
  }
  paragraphs.push(h("span", {}, flagBadge(result.diagnostics.flag), " ", result.diagnostics.flag.reasons[0]));
  container.append(verdict(result.verdict.headline, paragraphs));

  const chartBox = h("div", {});
  intervalChart(chartBox, {
    title: "Estimated value of the policy being evaluated",
    subtitle: `Dots are estimates and bars are ${level} bootstrap intervals.` + (observed ? " Highlighted rows disagree with the observed rate." : ""),
    rows: result.estimates.map((e) => ({
      key: e.key, label: e.label, value: e.value, low: e.low, high: e.high, flagged: e.consistent === false,
      flagText: "Disagrees with the observed click rate.",
      extra: observed ? [{ label: "Gap to observed", value: signed(e.error, digits) }] : [],
    })),
    references: observed ? [{ value: observed.value, label: "Observed click rate" }] : [],
    xLabel: "Average reward per round", format: f,
  });

  const columns = [
    { label: "Estimator", cell: (e) => [e.label, h("span", { class: "sub" }, e.family)] },
    { label: "Estimate", numeric: true, cell: (e) => f(e.value) },
    { label: `${level} interval`, numeric: true, cell: (e) => intervalText(e, digits) },
  ];
  if (observed) {
    columns.push(
      { label: "Gap", sub: "estimate − observed", numeric: true, cell: (e) => signed(e.error, digits) },
      { label: "Relative gap", numeric: true, cell: (e) => pct(e.relative_error) },
      { label: "Agrees", sub: "with the observed rate", cell: (e) => yesNo(e.consistent) });
  }
  container.append(section(observed ? "Estimates against the observed click rate" : "Estimates",
    observed
      ? h("span", {}, "The observed rate is ", h("strong", { class: "num" }, f(observed.value)),
        ` (${level} interval ${intervalText(observed, digits)}). It is a cross-check from a separate log, not ground truth. “Logged average” is what the logging policy itself earned.`)
      : "“Logged average” is what the logging policy itself earned, shown for scale.",
    chartBox,
    table(columns, result.estimates, { names: true, caption: "Estimates from the logged data", rowClass: (e) => (e.consistent === false ? "is-flagged" : null) }),
    h("p", { class: "chart__note" },
      `Policy evaluated: ${result.target.label}. Reward model: ${result.model_kind === "additive" ? "additive (shared context effect, item effect, position effect)" : "one model per item"}.`)));

  const c = result.contract;
  container.append(section("Shared logged-data contract",
    `Both logs were validated and aligned on ${int(c.n_actions)} items` + (c.n_positions > 1 ? ` and ${int(c.n_positions)} positions.` : "."),
    h("div", { class: "contract" },
      contractList(labels.logged || "Logged data", c.logged, digits),
      c.reference ? contractList(labels.reference || "Reference log", c.reference, digits) : null),
    c.notes.length ? h("ul", { class: "contract__notes" }, c.notes.map((note) => h("li", {}, note))) : null));

  container.append(gate(result.diagnostics));
}
