// The simulation lab's report: verdict, estimates against truth, the overlap gate, and per-round views.
import { clear, h, int, num, pct, signed } from "../lib/dom.js";
import { ESTIMATOR_COLOR, INK, SERIES } from "../charts/base.js";
import { intervalChart } from "../charts/interval.js";
import { lineChart } from "../charts/lines.js";
import { flagBadge, gate, intervalText, levelText, section, table, verdict, yesNo } from "./common.js";

function verdictParagraphs(r, level) {
  const v = r.verdict;
  const out = [];
  out.push(h("span", {}, "Before/after reports a lift of ", h("strong", {}, signed(v.naive_lift)),
    v.naive_lift_low !== null ? ` (${level} interval ${signed(v.naive_lift_low)} to ${signed(v.naive_lift_high)}).` : "."));
  out.push(h("span", {}, `On the same ${int(r.n)} logged rounds, doubly robust estimates `, h("strong", {}, signed(v.dr_lift)),
    v.dr_lift_low !== null ? ` (${signed(v.dr_lift_low)} to ${signed(v.dr_lift_high)}).` : "."));
  const inside = v.dr_interval_covers_truth;
  out.push(h("span", {}, "The exact counterfactual lift is ", h("strong", {}, signed(v.true_lift)),
    inside === null ? "." : inside ? ", inside the doubly robust interval." : ", outside the doubly robust interval."));
  return out;
}

function estimateRows(r, measure) {
  const truth = measure === "lift" ? r.truth.lift : r.truth.target;
  return r.estimates.map((e) => {
    const value = measure === "lift" ? e.lift : e.value;
    const low = measure === "lift" ? e.lift_low : e.low;
    const high = measure === "lift" ? e.lift_high : e.high;
    const covers = low === null || low === undefined ? null : low <= truth && truth <= high;
    return {
      key: e.key, label: e.label, value, low, high, flagged: covers === false,
      flagText: "The interval misses the true value.",
      extra: [
        { label: "Distance from truth", value: signed(value - truth) },
        { label: "Interval covers truth", value: covers === null ? "n/a" : covers ? "Yes" : "No" },
      ],
    };
  });
}

function roundDetail(r, level) {
  const node = h("div", { class: "report__stack" });
  const chartBox = h("div", {});
  const tableBox = h("div", {});
  const state = { measure: "value" };
  const draw = () => {
    clear(chartBox);
    clear(tableBox);
    const lift = state.measure === "lift";
    intervalChart(chartBox, {
      title: lift ? "Lift of the new policy over the old one" : "Value of the new policy on the logged rounds",
      subtitle: `Dots are estimates and bars are ${level} bootstrap intervals. Highlighted rows miss the truth.`,
      rows: estimateRows(r, state.measure),
      references: lift
        ? [{ value: r.truth.lift, label: "True lift" }, { value: 0, label: "No change" }]
        : [{ value: r.truth.target, label: "True counterfactual" }, { value: r.observed.before, label: "Old policy, observed" }],
      xLabel: lift ? "Average reward gained per round" : "Average reward per round",
      format: lift ? (v) => signed(v) : (v) => num(v),
      includeZero: lift,
    });
    const name = { label: "Estimator", cell: (e) => [e.label, h("span", { class: "sub" }, e.family)] };
    const columns = lift ? [
      name,
      { label: "Lift", sub: "over the old policy", numeric: true, cell: (e) => signed(e.lift) },
      { label: `${level} interval`, numeric: true, cell: (e) => intervalText({ low: e.lift_low, high: e.lift_high }, 3, signed) },
      { label: "Error", sub: "lift − true lift", numeric: true, cell: (e) => signed(e.lift_error) },
      { label: "Covers the true lift", cell: (e) => yesNo(e.lift_covers) },
    ] : [
      name,
      { label: "Estimate", numeric: true, cell: (e) => num(e.value) },
      { label: `${level} interval`, numeric: true, cell: (e) => intervalText(e) },
      { label: "Error", sub: "estimate − truth", numeric: true, cell: (e) => signed(e.error) },
      { label: "Relative error", numeric: true, cell: (e) => pct(e.relative_error) },
      { label: "Covers truth", cell: (e) => yesNo(e.covers) },
    ];
    tableBox.append(table(columns, r.estimates, {
      names: true,
      caption: lift ? "Estimated lift, intervals and errors" : "Estimates, intervals and errors",
      rowClass: (e) => ((lift ? e.lift_covers : e.covers) === false ? "is-flagged" : null),
    }));
  };
  const toggle = h("div", { class: "segmented", role: "group", "aria-label": "Measure" },
    ["value", "lift"].map((m) => {
      const button = h("button", { type: "button", "aria-pressed": String(m === state.measure) },
        m === "value" ? "Value" : "Lift over the old policy");
      button.addEventListener("click", () => {
        state.measure = m;
        toggle.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
        draw();
      });
      return button;
    }));
  draw();

  node.append(section("Estimates against the exact counterfactual",
    h("span", {}, "The new policy's true value on these rounds is ", h("strong", { class: "num" }, num(r.truth.target)),
      ". The old policy's is ", h("strong", { class: "num" }, num(r.truth.logging)),
      `, and it logged an average of ${num(r.observed.before)}. After the switch, on drifted contexts, the new policy averaged ${num(r.observed.after)}.`),
    toggle, chartBox, tableBox,
    h("p", { class: "chart__note" }, (r.shrinkage_lambda
      ? `DR with shrinkage used λ = ${int(r.shrinkage_lambda)}, chosen by SLOPE. `
      : "SLOPE chose no shrinkage here, so DR with shrinkage uses the unclipped weights. ")
      + "The direct method's interval reflects the spread of contexts only, not error in the reward model.")));
  node.append(gate(r.diagnostics));
  return node;
}

function acrossRounds(rounds) {
  const x = rounds.map((r) => r.round);
  const byKey = (r, key) => r.estimates.find((e) => e.key === key);
  const keys = rounds[0].estimates.map((e) => e.key);
  const errors = h("div", {});
  const overlap = h("div", {});
  const lifts = h("div", {});

  lineChart(errors, {
    title: "How far each estimate lands from the truth, round by round",
    subtitle: "Absolute error. The deployed policy is refit, and gets greedier, between rounds.",
    x, xLabel: "Deployment round", yLabel: "Absolute error",
    series: keys.map((key) => ({
      key, label: byKey(rounds[0], key).label, short: byKey(rounds[0], key).short, color: ESTIMATOR_COLOR[key],
      values: rounds.map((r) => Math.abs(byKey(r, key).error)),
    })),
    table: {
      caption: "Absolute error by round",
      columns: ["Round", ...keys.map((key) => byKey(rounds[0], key).short)],
      rows: rounds.map((r) => [`Round ${r.round}`, ...keys.map((key) => num(Math.abs(byKey(r, key).error)))]),
    },
  });

  lineChart(lifts, {
    title: "What before/after says, what doubly robust says, and the truth",
    subtitle: "Lift of the new policy over whatever is deployed in that round.",
    x, xLabel: "Deployment round", yLabel: "Lift", format: (v) => signed(v),
    series: [
      { label: "True lift", short: "Truth", color: INK, dash: true, values: rounds.map((r) => r.truth.lift) },
      { label: "Naive before/after", short: "Naive", color: ESTIMATOR_COLOR.naive, values: rounds.map((r) => byKey(r, "naive").lift) },
      { label: "Doubly robust", short: "DR", color: ESTIMATOR_COLOR.dr, values: rounds.map((r) => byKey(r, "dr").lift) },
    ],
    table: {
      caption: "Lift by round",
      columns: ["Round", "True lift", "Naive before/after", "Doubly robust"],
      rows: rounds.map((r) => [`Round ${r.round}`, signed(r.truth.lift), signed(byKey(r, "naive").lift), signed(byKey(r, "dr").lift)]),
    },
  });

  lineChart(overlap, {
    title: "Effective sample size as a share of logged rounds",
    subtitle: "Later logs cover less of the action space, so less of each log is usable.",
    x, xLabel: "Deployment round", percent: true, format: (v) => pct(v),
    series: [{ label: "Effective sample size", color: SERIES[0], values: rounds.map((r) => r.diagnostics.ess_ratio) }],
  });

  const columns = [
    { label: "Round", cell: (r) => `Round ${r.round}` },
    { label: "Deployed policy", cell: (r) => r.logging_policy.label },
    { label: "Top action share", sub: "greediness", numeric: true, cell: (r) => pct(r.logging_policy.mean_top_probability, 0) },
    { label: "Context shift", sub: "standard deviations", numeric: true, cell: (r) => num(r.context_shift, 2) },
    { label: "Effective sample", numeric: true, cell: (r) => pct(r.diagnostics.ess_ratio) },
    { label: "Weights clipped", numeric: true, cell: (r) => pct(r.diagnostics.clipped_share, 2) },
    { label: "Flag", cell: (r) => flagBadge(r.diagnostics.flag) },
  ];
  return section("Across deployment rounds",
    "Each round logs under the deployed policy, evaluates the new policy on those logs, then refits the deployed policy on its own data.",
    errors, lifts, overlap, table(columns, rounds, { caption: "Overlap by deployment round" }));
}

export function renderSimulation(container, run) {
  const result = run.result;
  const rounds = result.rounds;
  const level = levelText(result.config.ci_level);
  const first = rounds[0];
  container.append(verdict(first.verdict.headline, [
    ...verdictParagraphs(first, level),
    h("span", {}, flagBadge(first.diagnostics.flag), " ", first.diagnostics.flag.reasons[0]),
    rounds.length > 1 ? `This is round 1 of ${rounds.length}. Later rounds are below.` : null,
  ]));

  if (rounds.length > 1) container.append(acrossRounds(rounds));

  const detail = h("div", {});
  const showRound = (index) => {
    clear(detail);
    detail.append(roundDetail(rounds[index], level));
  };
  if (rounds.length > 1) {
    const picker = h("div", { class: "segmented", role: "group", "aria-label": "Deployment round" },
      rounds.map((r, i) => {
        const button = h("button", { type: "button", "aria-pressed": String(i === 0) }, `Round ${r.round}`);
        button.addEventListener("click", () => {
          picker.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
          showRound(i);
        });
        return button;
      }));
    container.append(h("div", { class: "report__picker" }, h("h3", { class: "panel__title" }, "One round in detail"), picker));
  }
  container.append(detail);
  showRound(0);
}
