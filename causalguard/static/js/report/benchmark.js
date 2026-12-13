// The benchmark's report: the three claims, the metric table, error growth and the flag test.
import { clear, h, icon, int, num, pct, signed } from "../lib/dom.js";
import { ESTIMATOR_COLOR, SERIES, STATUS_COLOR } from "../charts/base.js";
import { barChart } from "../charts/bars.js";
import { lineChart } from "../charts/lines.js";
import { scatterChart } from "../charts/scatter.js";
import { FLAG_LABEL, flagFromLevel, levelText, section, table } from "./common.js";

const STATUS = {
  supported: { text: "Supported in this run", css: "yes", icon: "check" },
  not_supported: { text: "Not supported in this run", css: "no", icon: "cross" },
  not_testable: { text: "Could not be tested in this run", css: "na", icon: null },
};

function claims(result) {
  const supported = result.summary.claims_supported;
  const total = result.summary.claims_total;
  const headline = supported === total ? `All ${total} claims held.` : `${supported} of ${total} claims held.`;
  return h("section", { class: "verdict panel" },
    h("h2", { class: "verdict__headline" }, h("span", { class: "marked" }, headline)),
    h("p", { class: "verdict__text" },
      `${int(result.n_seeds)} seeds, ${int(result.n_rounds)} deployment ${result.n_rounds === 1 ? "round" : "rounds"} each, `
      + `${int(result.n_cells)} evaluations in all. The abstract states one claim to test; it is split here into its three parts.`),
    h("ol", { class: "claims" }, result.claims.map((claim) => {
      const status = STATUS[claim.status];
      return h("li", { class: "claims__item" },
        h("h3", { class: "claims__statement" }, claim.statement),
        h("p", { class: `mark mark--${status.css}` }, status.icon ? icon(status.icon) : null, status.text),
        h("p", { class: "claims__evidence" }, claim.evidence));
    })));
}

// A rate with its exact interval underneath. Runs saved before intervals were stored show the rate alone.
function withInterval(value, ci, format) {
  if (value === null || value === undefined) return "n/a";
  // Non-breaking spaces keep an interval on one line in a narrow column.
  return ci ? [format(value), h("span", { class: "sub" }, `${format(ci[0])}\u00a0to\u00a0${format(ci[1])}`)] : format(value);
}

function metrics(result, level) {
  const whole = (v) => pct(v, 0);
  const columns = [
    { label: "Estimator", cell: (e) => [e.label, h("span", { class: "sub" }, e.family)] },
    { label: "RMSE", sub: "95% interval", numeric: true, cell: (e) => withInterval(e.rmse, e.rmse_ci, (v) => num(v, 4)) },
    { label: "Bias", numeric: true, cell: (e) => signed(e.bias, 4) },
    { label: "Relative error", sub: "mean", numeric: true, cell: (e) => pct(e.mean_relative_error) },
    { label: "Misses by over " + pct(result.flag_test.threshold, 0), sub: "95% interval", numeric: true,
      cell: (e) => withInterval(e.failure_rate, e.failure_ci, whole) },
    { label: `${level} coverage`, sub: "95% interval", numeric: true, cell: (e) => withInterval(e.coverage, e.coverage_ci, whole) },
    { label: "Interval width", sub: "mean", numeric: true, cell: (e) => num(e.mean_width, 4) },
  ];
  const rmse = h("div", {});
  const coverage = h("div", {});
  barChart(rmse, {
    title: "Root mean squared error against the exact counterfactual",
    subtitle: "Lower is better. Every seed and round counts once.",
    items: result.estimators.map((e) => ({ label: e.label, value: e.rmse })),
    xLabel: "RMSE", format: (v) => num(v, 4),
  });
  barChart(coverage, {
    title: `How often the ${level} interval contains the truth`,
    subtitle: "An honest interval reaches the dashed line. Well short of it, the interval is overconfident.",
    items: result.estimators.map((e) => ({ label: e.label, value: e.coverage })),
    xLabel: "Share of evaluations", percent: true, format: (v) => pct(v, 0), max: 1,
    reference: { value: result.config.ci_level, label: `Nominal ${level}` },
  });
  return section("Error, coverage and width",
    "Each estimate is compared with the new policy's exact value on the same logged rounds. The small figures under a number are its 95% interval: exact (Clopper-Pearson) for a share of evaluations, from resampling whole seeds for RMSE. With 100 evaluations a measured 90% is compatible with anything from 82% to 95%. The direct method's and the shrinkage estimator's own intervals leave out their bias, so their coverage is expected to fall short.",
    table(columns, result.estimators, { caption: "Error and interval metrics by estimator", names: true }), rmse, coverage);
}

function ranking(result) {
  const ranked = result.estimators.filter((e) => e.spearman !== null);
  const chartBox = h("div", {});
  barChart(chartBox, {
    title: "Spearman rank correlation between estimated and true policy values",
    subtitle: "1 means the estimator orders the candidate policies exactly as the truth does.",
    items: ranked.map((e) => ({ label: e.label, value: e.spearman })),
    xLabel: "Rank correlation", format: (v) => num(v, 3), max: 1,
  });
  return section("Does the estimator pick the right winner?",
    "In every evaluation, seven candidate policies are valued from the same log: six that range from deliberately bad to near-optimal, plus the new policy. Before/after cannot rank policies that were never deployed, so it has no score here.",
    chartBox,
    table([
      { label: "Estimator", cell: (e) => [e.label, h("span", { class: "sub" }, e.family)] },
      { label: "Spearman", sub: "mean rank correlation, 95% interval over seeds", numeric: true,
        cell: (e) => withInterval(e.spearman, e.spearman_ci, (v) => num(v, 3)) },
      { label: "Picks the best policy", sub: "share of evaluations, exact 95% interval", numeric: true,
        cell: (e) => withInterval(e.picks_winner, e.picks_winner_ci, (v) => pct(v, 0)) },
    ], ranked, { caption: "Ranking metrics by estimator", names: true }));
}

function growth(result) {
  if (result.n_rounds < 2) return null;
  const x = result.rounds.map((r) => r.round);
  const errors = h("div", {});
  const overlap = h("div", {});
  lineChart(errors, {
    title: "Error growth across deployment rounds",
    subtitle: "RMSE over seeds at each round, as the deployed policy refits and contexts drift.",
    x, xLabel: "Deployment round", yLabel: "RMSE", format: (v) => num(v, 4),
    series: result.estimators.map((e) => ({ label: e.label, short: e.short, color: ESTIMATOR_COLOR[e.key], values: e.rmse_by_round })),
    table: {
      caption: "RMSE by deployment round",
      columns: ["Round", ...result.estimators.map((e) => e.short)],
      rows: result.rounds.map((r, i) => [`Round ${r.round}`, ...result.estimators.map((e) => num(e.rmse_by_round[i], 4))]),
    },
  });
  lineChart(overlap, {
    title: "Effective sample size as a share of logged rounds",
    subtitle: "Mean over seeds. This is the feedback effect: each refit leaves less of the next log usable.",
    x, xLabel: "Deployment round", percent: true, format: (v) => pct(v),
    series: [{ label: "Effective sample size", color: SERIES[0], values: result.rounds.map((r) => r.mean_ess_ratio) }],
  });
  const columns = [
    { label: "Round", cell: (r) => `Round ${r.round}` },
    { label: "Effective sample", sub: "mean", numeric: true, cell: (r) => pct(r.mean_ess_ratio) },
    { label: "Context shift", sub: "standard deviations", numeric: true, cell: (r) => num(r.context_shift, 2) },
    { label: "Reliable", numeric: true, cell: (r) => int(r.flags.reliable) },
    { label: "Caution", numeric: true, cell: (r) => int(r.flags.caution) },
    { label: "Unreliable", numeric: true, cell: (r) => int(r.flags.unreliable) },
  ];
  return section("The feedback loop",
    "The abstract's first addition to the standard recipe: error measured over successive rounds instead of on one static log.",
    errors, overlap, table(columns, result.rounds, { caption: "Overlap and flags by round" }));
}

// The flag scored as a classifier: a two-by-two table with precision, recall and how often it is raised.
function confusionTable(c, flagLabel, failLabel) {
  if (!c) return null;                                     // runs saved before this was stored
  const share = (v) => (v === null || v === undefined ? "n/a" : pct(v, 0));
  const rows = [
    { name: flagLabel, failed: c.tp, passed: c.fp },
    { name: "Not raised", failed: c.fn, passed: c.tn },
  ];
  return h("div", {},
    table([
      { label: "Flag", cell: (r) => r.name },
      { label: failLabel, numeric: true, cell: (r) => int(r.failed) },
      { label: "None of them failed", numeric: true, cell: (r) => int(r.passed) },
    ], rows, { caption: `${flagLabel} against: ${failLabel}`, names: true }),
    h("p", { class: "chart__note" },
      `Raised in ${share(c.flagged_share)} of evaluations. Precision ${share(c.precision)}: of the evaluations it flagged, that share failed. `
      + `Recall ${share(c.recall)}: of the failures, that share was flagged. Without the flag, ${share(c.failure_rate_unflagged)} failed.`));
}

function flagTest(result) {
  const test = result.flag_test;
  const threshold = test.threshold;
  const columns = [
    { label: "Flag", cell: (l) => flagFromLevel(l.level) },
    { label: "Evaluations", numeric: true, cell: (l) => int(l.cells) },
    { label: "IPW failed", numeric: true, cell: (l) => (l.cells ? pct(l.failure_rate.ipw, 0) : "n/a") },
    { label: "SNIPW failed", numeric: true, cell: (l) => (l.cells ? pct(l.failure_rate.snipw, 0) : "n/a") },
    { label: "DR failed", numeric: true, cell: (l) => (l.cells ? pct(l.failure_rate.dr, 0) : "n/a") },
    { label: "DR relative error", sub: "mean", numeric: true, cell: (l) => (l.cells ? pct(l.mean_relative_error.dr) : "n/a") },
  ];
  const chartBox = h("div", {});
  const state = { key: "ipw" };
  const names = { ipw: "IPW", snipw: "Self-normalized IPW", dr: "Doubly robust" };
  const draw = () => {
    clear(chartBox);
    scatterChart(chartBox, {
      title: `${names[state.key]}: relative error against effective sample size`,
      subtitle: "One mark per evaluation. If the flag works, the misses are among the flagged marks, which gather where little effective sample is left.",
      points: result.cells.map((c) => ({ x: c.ess_ratio, y: c.relative_error[state.key], group: c.flag,
        label: `Seed ${c.seed}, round ${c.round}`, cell: c })),
      groups: [
        { key: "reliable", label: "Reliable", color: STATUS_COLOR.reliable, shape: "circle" },
        { key: "caution", label: "Caution", color: STATUS_COLOR.caution, shape: "triangle" },
        { key: "unreliable", label: "Unreliable", color: STATUS_COLOR.unreliable, shape: "square" },
      ],
      xLabel: "Effective sample size, share of logged rounds (log scale)", yLabel: "Relative error",
      hline: { value: threshold, label: `Failure threshold ${pct(threshold, 0)}` },
      yCap: Math.max(threshold * 8, 0.3),
      describe: (p) => [
        { label: "Flag", value: FLAG_LABEL[p.group] },
        { label: "Effective sample", value: pct(p.x) },
        { label: "Relative error", value: pct(p.y) },
      ],
      note: "Marks above the top of the chart are drawn at its edge.",
      table: {
        caption: "Failure rate by flag level",
        columns: ["Flag", "Evaluations", `${names[state.key]} failed`],
        rows: test.levels.map((l) => [l.label, int(l.cells), l.cells ? pct(l.failure_rate[state.key], 0) : "n/a"]),
      },
    });
  };
  const picker = h("div", { class: "segmented", role: "group", "aria-label": "Estimator" },
    Object.keys(names).map((key) => {
      const button = h("button", { type: "button", "aria-pressed": String(key === state.key) }, key === "dr" ? "DR" : key.toUpperCase());
      button.addEventListener("click", () => {
        state.key = key;
        picker.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
        draw();
      });
      return button;
    }));
  draw();
  const auc = test.auc;
  const aucText = ["ipw", "snipw", "dr"].filter((k) => auc[k] !== null).map((k) => `${names[k]} ${num(auc[k], 2)}`).join(", ");
  return section("Does the reliability flag predict failure?",
    `An estimate fails when it misses the truth by more than ${pct(threshold, 0)}. ` + (test.confusion
      ? "The flag is raised from the effective sample size and the spread of the logged rewards, before any estimate is read."
      // A run saved before the flag was calibrated: its levels came from the earlier rule.
      : "This run was saved before the flag was recalibrated: its levels came from the effective sample size as a share of the log and the share of clipped weights.")
      + " A miss of that size is partly chance, so the flag raises the odds of one; it cannot call each one.",
    table(columns, test.levels, { caption: "Failure rate by flag level" }),
    confusionTable(test.confusion, "Flag raised (caution or unreliable)", "IPW, SNIPW or DR failed"),
    confusionTable(test.unreliable_confusion, "Flag at unreliable", "SNIPW or DR failed"),
    aucText ? h("p", { class: "chart__note" },
      `Ranking evaluations by effective sample size alone separates failures from successes with an AUC of: ${aucText}. 0.5 is chance, 1 is perfect.`) : null,
    picker, chartBox);
}

export function renderBenchmark(container, run) {
  const result = run.result;
  const level = levelText(result.config.ci_level);
  container.append(claims(result), metrics(result, level), ranking(result));
  const loop = growth(result);
  if (loop) container.append(loop);
  container.append(flagTest(result));
}
