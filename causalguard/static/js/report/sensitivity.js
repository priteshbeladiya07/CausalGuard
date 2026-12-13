// The Γ sensitivity report: how wrong the propensities would have to be, and what the planted truth says.
import { h, num, signed } from "../lib/dom.js";
import { INK, INK_3 } from "../charts/base.js";
import { bandChart } from "../charts/band.js";
import { gate, intervalText, levelText, section, stats, table, verdict, yesNo } from "./common.js";

// The bound certifies or declines to certify. It does not detect confounding, so nothing here says "warned".
const OUTCOME = {
  artefact_and_warned: "The bound did not certify this result at the planted level, and the result is in fact an artefact.",
  artefact_and_missed: "The bound certified this result at the planted level, yet it is not real: sampling noise, which the bound at its point value leaves out.",
  real_but_uncertifiable: "The change is real, but at the planted level of confounding the bound could not certify it.",
  real_and_certified: "The change is real, and the bound certifies it at the planted level of confounding.",
  nothing_to_test: "",
};

function share(value) {
  return `${Math.round(100 * value)}%`;
}

// What the same bound does on data with nothing hidden, so a low value is not read as an alarm.
function conservativeNote(g) {
  const check = g.no_confounder_check;
  if (!check) return null;                                  // runs saved before the check was stored
  return h("p", { class: "notice notice--warn" },
    h("strong", {}, "Read this Γ as a conservative bound, not as a warning"),
    `It is the worst case over every way the propensities could be wrong. In ${check.scenario || "the default scenario"}, on ${check.datasets} simulated datasets with no hidden confounder, `
    + `it came out at 1.5 or less in ${share(check.share_at_or_below["1.5"])} of them and at 1.25 or less in ${share(check.share_at_or_below["1.25"])} `
    + `(median ${num(check.median, 2)}); with a strong confounder planted the median was ${num(check.median_with_strong_confounder, 2)}. `
    + "A low value mostly says the lift is small, and a larger lift gives a larger value. It does not say that confounding is present.");
}

function paragraphs(result, level) {
  const g = result.critical_gamma;
  const snipw = result.nominal.find((e) => e.key === "snipw");
  const planted = result.planted.quantiles;
  const word = g.direction === "decline" ? "decline" : "improvement";
  const excludesZero = snipw.lift_low !== null && (snipw.lift_low > 0 || snipw.lift_high < 0);
  const out = [];
  out.push(h("span", {}, "Using the recorded propensities, self-normalized IPW puts the new policy ",
    h("strong", {}, signed(g.apparent_lift)), " against the old one",
    snipw.lift_low !== null ? ` (${level} interval ${signed(snipw.lift_low)} to ${signed(snipw.lift_high)})` : "",
    excludesZero ? ", and the interval excludes zero." : "."));
  out.push(h("span", {}, "The true lift is ", h("strong", {}, signed(result.truth.lift)), ". ",
    result.verdict.lift_is_real === false
      ? `The apparent ${word} is an artefact of the hidden feature.`
      : result.verdict.lift_is_real ? `The ${word} is real, though its size is not what the estimate says.` : ""));
  if (g.point !== null && g.direction !== "none") {
    out.push(h("span", {}, `In the worst case the ${word} survives only while recorded propensities are off by less than a factor of `, h("strong", {}, num(g.point, 2)),
      g.conservative !== null && g.conservative !== undefined ? ` in odds (${num(g.conservative, 2)} once sampling noise is allowed for)` : " in odds",
      "; beyond that it could be zero. The planted confounder moves the true propensities by up to a factor of ",
      h("strong", {}, num(planted.max, 2)), ". ", OUTCOME[result.verdict.outcome]));
  }
  return out;
}

export function renderSensitivity(container, run) {
  const result = run.result;
  const level = levelText(result.config.ci_level);
  const g = result.critical_gamma;
  const planted = result.planted;
  container.append(verdict(result.verdict.headline, paragraphs(result, level)));
  const note = conservativeNote(g);
  if (note) container.append(note);

  const gammaText = (v) => (v === null || v === undefined ? `above ${num(g.scan_max, 1)}` : num(v, 2));
  const chartBox = h("div", {});
  bandChart(chartBox, {
    title: "What the new policy's value could be, as the propensities are trusted less",
    subtitle: "At Γ = 1 the recorded propensities are taken as exact. Each step right allows their odds to be off by that factor.",
    x: result.curve.map((c) => c.gamma),
    lower: result.curve.map((c) => c.lower), upper: result.curve.map((c) => c.upper),
    outerLower: result.curve.map((c) => c.lower_ci), outerUpper: result.curve.map((c) => c.upper_ci),
    bandLabel: "Range consistent with Γ", outerLabel: `With ${level} sampling interval`,
    hlines: [
      { value: result.truth.target, label: "True value of the new policy", color: INK, dash: true },
      { value: result.observed.logged_average, label: "Old policy, observed", color: INK_3 },
    ],
    vlines: [
      g.point !== null && g.direction !== "none" ? { x: g.point, label: `Worst case reaches zero at Γ ${num(g.point, 2)}` } : null,
    ].filter(Boolean),
    xLabel: "Γ: how far propensity odds may be off", yLabel: "Average reward per round",
    table: {
      caption: "Sensitivity bounds by Γ",
      columns: ["Γ", "Lower bound", "Upper bound", `Lower, ${level}`, `Upper, ${level}`],
      rows: result.curve.filter((_, i) => i % 4 === 0).map((c) => [num(c.gamma, 2), num(c.lower), num(c.upper), num(c.lower_ci), num(c.upper_ci)]),
    },
  });
  container.append(section("The Γ scan",
    "A marginal-sensitivity-style bound: each recorded propensity may be wrong by up to a factor Γ in odds, and the estimate is pushed as low and as high as that allows.",
    stats([
      { label: "Apparent lift", value: signed(g.apparent_lift), note: "self-normalized IPW, recorded propensities" },
      { label: "True lift", value: signed(result.truth.lift), note: "exact, from the simulator" },
      { label: g.direction === "decline" ? "Γ where the decline could vanish" : "Γ where the lift could vanish", value: gammaText(g.point),
        note: `worst case, before sampling noise; allowing for it: ${gammaText(g.conservative)}` },
      { label: "Γ where the bound reaches the truth", value: planted.needed_gamma === null ? "not reached" : num(planted.needed_gamma, 2),
        note: "the confounding that matters for this estimate" },
      { label: "Planted Γ, largest", value: num(planted.quantiles.max, 2), note: `half of rounds are within ${num(planted.quantiles.p50, 2)}` },
    ]),
    chartBox));

  const rows = [...result.nominal, {
    key: "oracle", label: "Self-normalized IPW with the true propensities", family: "Not available to an analyst",
    value: result.oracle.value, low: null, high: null, error: result.oracle.error, covers: null,
  }];
  container.append(section("Estimates with the recorded propensities",
    h("span", {}, "The true value of the new policy is ", h("strong", { class: "num" }, num(result.truth.target)),
      ". Every interval below is computed correctly and still misses, because the bias comes from something the data does not contain."),
    table([
      { label: "Estimator", cell: (e) => [e.label, h("span", { class: "sub" }, e.family)] },
      { label: "Estimate", numeric: true, cell: (e) => num(e.value) },
      { label: `${level} interval`, numeric: true, cell: (e) => intervalText(e) },
      { label: "Error", sub: "estimate − truth", numeric: true, cell: (e) => signed(e.error) },
      { label: "Covers truth", cell: (e) => yesNo(e.covers) },
    ], rows, { names: true, caption: "Estimates under hidden confounding", rowClass: (e) => (e.covers === false ? "is-flagged" : null) })));

  container.append(section("Checking the bound against the planted answer",
    "Because the confounder was planted, the distance between true and recorded propensities is known exactly. At a Γ that covers the logged rounds, the bound should contain the truth.",
    table([
      { label: "Level", cell: (c) => c.label },
      { label: "Γ", numeric: true, cell: (c) => num(c.gamma, 2) },
      { label: "Bound on the value", sub: `with its ${level} sampling interval`, numeric: true,
        cell: (c) => (c.lower_ci === undefined || c.lower_ci === null ? `${num(c.lower)} to ${num(c.upper)}` : `${num(c.lower_ci)} to ${num(c.upper_ci)}`) },
      { label: "Contains the truth", cell: (c) => yesNo(c.contains_truth) },
    ], planted.checks, { caption: "Bound checks at the planted level of confounding" }),
    h("p", { class: "chart__note" },
      "The bound is a worst case over every way the propensities could be wrong, which is why it is far wider than the bias the planted confounder actually causes.")));

  container.append(gate(result.diagnostics, {
    note: "The gate checks overlap, not confounding. It cannot see a hidden feature, so a clean flag here is expected and is not reassurance.",
  }));
}
