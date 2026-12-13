// One controller for the four engine tools: fill the form from a preset, validate it, queue the run,
// show progress stage by stage, then render the saved run.
import { api } from "../lib/api.js";
import { clear, h, pageData, show } from "../lib/dom.js";
import { busy, clearErrors, setFieldError, showErrors } from "../lib/forms.js";
import { cancelJob, runJob } from "../lib/jobs.js";
import { toast } from "../lib/toast.js";
import { renderRun } from "../report/index.js";

const data = pageData();
const form = document.getElementById("tool-form");
const presetSelect = document.getElementById("f-preset");
const presetText = document.getElementById("preset-description");
const runButton = document.getElementById("run-button");
const resetButton = document.getElementById("reset-button");
const cancelButton = document.getElementById("cancel-button");
const results = document.getElementById("results");
const panes = {
  empty: document.getElementById("results-empty"),
  progress: document.getElementById("results-progress"),
  error: document.getElementById("results-error"),
  report: document.getElementById("results-report"),
};
const stageList = document.getElementById("progress-stages");
const progressBar = document.getElementById("progress-bar");
const progressFill = document.getElementById("progress-fill");
const params = Object.fromEntries(data.params.map((p) => [p.key, p]));
const control = {};
let extension = null;      // tool-specific hooks (the real-logs page adds its log pickers)

// ------------------------------------------------------------------ the form
function setValues(values) {
  for (const [key, value] of Object.entries(values)) {
    const input = form.elements[key];
    if (!input || !(key in params)) continue;
    input.value = params[key].kind === "choice" && typeof value === "number" ? value.toFixed(2) : String(value);
  }
  updateVisibility();
}

function applyPreset(id) {
  const preset = data.presets.find((p) => p.id === id);
  if (!preset) return;
  const seed = form.elements.seed ? form.elements.seed.value : null;
  setValues({ ...data.defaults, ...preset.values });
  if (seed !== null && seed !== "") form.elements.seed.value = seed;   // a new starting point keeps your seed
  if (presetText) presetText.textContent = preset.description;
  clearErrors(form);
}

function markCustom() {
  if (!presetSelect) return;
  const custom = presetSelect.querySelector('option[value="custom"]');
  custom.hidden = false;
  presetSelect.value = "custom";
  if (presetText) presetText.textContent = "Edited from a starting point.";
}

/** Show a field only when the setting it depends on has one of the values that make it relevant. */
function updateVisibility() {
  form.querySelectorAll("[data-show-key]").forEach((field) => {
    const other = form.elements[field.dataset.showKey];
    const visible = other ? field.dataset.showValues.split(",").includes(other.value) : true;
    field.hidden = !visible;
  });
  form.querySelectorAll("details[data-group]").forEach((group) => {
    const fields = Array.from(group.querySelectorAll("[data-field]"));
    group.hidden = fields.length > 0 && fields.every((field) => field.hidden);
  });
}

function numberText(value) {
  return Number.isInteger(value) ? value.toLocaleString("en-US") : String(value);
}

/** The same rules the server applies, so most mistakes are caught before a request is made. */
function validate() {
  const config = {};
  const errors = {};
  for (const p of data.params) {
    const field = form.querySelector(`[data-field="${p.key}"]`);
    const input = form.elements[p.key];
    if (!input) continue;
    if (field && field.hidden) continue;        // not relevant to this scenario: the server uses its default
    const raw = input.value.trim();
    if (p.kind === "choice") { config[p.key] = raw; continue; }
    if (raw === "") { errors[p.key] = `Enter a value for ${p.label.toLowerCase()}.`; continue; }
    const value = Number(raw);
    if (!Number.isFinite(value)) { errors[p.key] = `${p.label} must be a number.`; continue; }
    if (p.kind === "int" && !Number.isInteger(value)) { errors[p.key] = `${p.label} must be a whole number.`; continue; }
    if ((p.min !== null && value < p.min) || (p.max !== null && value > p.max)) {
      errors[p.key] = `${p.label} must be between ${numberText(p.min)} and ${numberText(p.max)}.`;
      continue;
    }
    config[p.key] = value;
  }
  if (extension && extension.collect) extension.collect(config, errors);
  return { config, errors };
}

// ------------------------------------------------------------------ results area
function showPane(name, { keepReport = false } = {}) {
  for (const [key, node] of Object.entries(panes)) {
    if (key === "report" && keepReport && !node.hidden) continue;
    show(node, key === name);
  }
  panes.report.classList.toggle("is-loading", name === "progress" && !panes.report.hidden);
}

function drawProgress(job) {
  const stages = job.stages || data.stages;
  const current = Math.max(0, stages.findIndex((s) => s.key === job.stage));
  clear(stageList);
  stages.forEach((stage, i) => {
    const state = job.status === "succeeded" || i < current ? "is-done" : i === current ? "is-active" : "";
    stageList.append(h("li", { class: state, "aria-current": state === "is-active" ? "step" : null },
      h("span", {}, stage.label,
        state === "is-active" && job.message ? h("span", { class: "stages__message" }, job.message) : null)));
  });
  const percent = Math.round((job.progress || 0) * 100);
  progressFill.style.width = `${percent}%`;
  progressBar.setAttribute("aria-valuenow", String(percent));
}

function showFailure(title, text) {
  document.getElementById("error-title").textContent = title + " ";
  document.getElementById("error-text").textContent = text;
  showPane("error", { keepReport: true });
  panes.report.classList.remove("is-loading");
  panes.error.focus();
}

async function showRun(slug, { announce = false } = {}) {
  const run = (await api.get(`/api/runs/${slug}`)).run;
  renderRun(panes.report, run, {
    linkToPage: true,
    onDeleted: () => { clear(panes.report); showPane("empty"); },
  });
  showPane("report");
  panes.report.classList.remove("is-loading");
  if (announce) results.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function submit(event) {
  event.preventDefault();
  const { config, errors } = validate();
  if (Object.keys(errors).length) {
    showErrors(form, errors, "Some settings need attention.");
    return;
  }
  clearErrors(form);
  const done = busy(runButton, data.labels.running);
  cancelButton.disabled = false;
  drawProgress({ stage: data.stages[0].key, progress: 0, message: "Sending the request" });
  showPane("progress", { keepReport: true });
  if (window.matchMedia("(max-width: 62rem)").matches) results.scrollIntoView({ behavior: "smooth", block: "start" });
  try {
    const job = await runJob({ kind: data.kind, config }, { onProgress: drawProgress, control });
    await showRun(job.run_slug, { announce: true });
    if (extension && extension.afterRun) extension.afterRun();
  } catch (error) {
    if (error.cancelled) {
      toast("Run cancelled.");
      showPane(panes.report.childElementCount ? "report" : "empty");
      panes.report.classList.remove("is-loading");
    } else if (error.fields && Object.keys(error.fields).length) {
      showPane(panes.report.childElementCount ? "report" : "empty");
      panes.report.classList.remove("is-loading");
      showErrors(form, error.fields, error.message);
    } else {
      showFailure(error.status === 429 ? "Too many runs at once." : "The run did not finish.", error.message);
    }
  } finally {
    done();
    control.jobId = null;
  }
}

// ------------------------------------------------------------------ wiring
form.addEventListener("submit", submit);
form.addEventListener("input", (event) => {
  const field = event.target.closest("[data-field]");
  if (!field) return;
  if (field.classList.contains("field--invalid")) setFieldError(form, field.dataset.field, "");
  if (event.target === presetSelect) return;
  updateVisibility();
  if (field.dataset.field in params && field.dataset.field !== "seed") markCustom();
});

if (presetSelect) {
  presetSelect.addEventListener("change", () => {
    if (presetSelect.value === "custom") return;
    presetSelect.querySelector('option[value="custom"]').hidden = true;
    applyPreset(presetSelect.value);
  });
}

resetButton.addEventListener("click", () => {
  if (presetSelect) {
    const id = presetSelect.value === "custom" ? data.presets[0].id : presetSelect.value;
    presetSelect.querySelector('option[value="custom"]').hidden = true;
    presetSelect.value = id;
    applyPreset(id);
  } else {
    setValues(data.defaults);
    clearErrors(form);
  }
  toast("Settings reset.");
});

form.querySelectorAll("[data-new-seed]").forEach((button) => {
  button.addEventListener("click", () => {
    form.elements.seed.value = String(1 + Math.floor(Math.random() * 999999));
    setFieldError(form, "seed", "");
  });
});

cancelButton.addEventListener("click", async () => {
  if (!control.jobId) return;
  cancelButton.disabled = true;
  try { await cancelJob(control.jobId); } catch (error) { toast(error.message, "error"); cancelButton.disabled = false; }
});

async function start() {
  updateVisibility();
  if (data.kind === "real_log") {
    extension = await (await import("./reallogs.js")).setup({ form, data });
  }
  const query = new URLSearchParams(window.location.search);
  const from = query.get("from");
  if (from) {
    try {
      const run = (await api.get(`/api/runs/${encodeURIComponent(from)}`)).run;
      if (run.kind === data.kind) {
        setValues(run.config);
        if (extension && extension.restore) extension.restore(run.config);
        if (query.get("fresh") && form.elements.seed) form.elements.seed.value = String(1 + Math.floor(Math.random() * 999999));
        markCustom();
        if (presetText) presetText.textContent = `Settings loaded from “${run.title}”.`;
        toast(query.get("fresh") ? "Settings loaded with a fresh seed. Run it when you are ready." : "Settings loaded from the saved run.");
      }
    } catch (error) {
      toast("That run's settings could not be loaded.", "error");
    }
    return;
  }
  const preset = query.get("preset");
  if (preset && presetSelect && data.presets.some((p) => p.id === preset)) {
    presetSelect.value = preset;
    applyPreset(preset);
  }
  const seed = query.get("seed");
  if (seed && form.elements.seed && /^\d{1,10}$/.test(seed)) form.elements.seed.value = seed;
}

start();
