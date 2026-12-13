// The home page's live check: a small lab run on a fresh seed, answered by the server straight away.
import { api } from "../lib/api.js";
import { clear, duration, h, num, signed } from "../lib/dom.js";
import { busy } from "../lib/forms.js";
import { intervalChart } from "../charts/interval.js";

const chart = document.getElementById("live-chart");
const verdict = document.getElementById("live-verdict");
const meta = document.getElementById("live-meta");
const rerun = document.getElementById("live-rerun");
const open = document.getElementById("live-open");
const SHOWN = ["naive", "ipw", "dr"];

function draw(result) {
  clear(chart);
  const truth = result.truth.target;
  intervalChart(chart, {
    title: "Value of the new policy on the logged rounds",
    subtitle: "Dots are estimates, bars are 95% intervals. A highlighted row misses the truth.",
    rows: result.estimates.filter((e) => SHOWN.includes(e.key)).map((e) => ({
      label: e.label, value: e.value, low: e.low, high: e.high, flagged: e.covers === false,
      flagText: "The interval misses the true value.",
      extra: [{ label: "Distance from truth", value: signed(e.value - truth) }],
    })),
    references: [{ value: truth, label: "True counterfactual" }],
    xLabel: "Average reward per round",
    table: {
      caption: "Estimates from the live check",
      columns: ["Estimator", "Estimate", "95% interval", "Distance from truth"],
      rows: result.estimates.map((e) => [e.label, num(e.value), `${num(e.low)} to ${num(e.high)}`, signed(e.value - truth)]),
    },
  });
  const v = result.verdict;
  clear(verdict);
  verdict.append(h("span", { class: "marked" }, v.headline),
    h("span", { class: "live__numbers num" },
      `Before/after reports a lift of ${signed(v.naive_lift)}. Doubly robust estimates ${signed(v.dr_lift)}. The true lift is ${signed(v.true_lift)}.`));
  verdict.hidden = false;
  meta.textContent = `Seed ${result.seed}, ${duration(result.elapsed_ms)}`;
  open.href = `/lab?preset=${encodeURIComponent(result.preset)}&seed=${result.seed}`;
}

async function check() {
  const done = busy(rerun, "Running");
  chart.classList.add("is-loading");
  try {
    draw(await api.post("/api/quick-check", {}));
  } catch (error) {
    clear(chart);
    chart.append(h("p", { class: "notice notice--error" }, h("span", {}, h("strong", {}, "The check did not run."), ` ${error.message}`)));
    verdict.hidden = true;
    meta.textContent = "";
  } finally {
    chart.classList.remove("is-loading");
    done();
  }
}

rerun.addEventListener("click", check);
check();
