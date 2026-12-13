// The saved-runs list: filter by tool, search by name, page through.
import { api } from "../lib/api.js";
import { clear, h, num, pct, signed, when } from "../lib/dom.js";
import { flagFromLevel } from "../report/common.js";
import { TOOL_PATH } from "../report/index.js";

const list = document.getElementById("runs-list");
const status = document.getElementById("runs-status");
const pager = document.getElementById("runs-pager");
const filters = document.getElementById("filters");
const state = { page: 1, kind: "", q: "" };

function headline(run) {
  const s = run.summary || {};
  if (run.kind === "simulation") {
    return `${s.headline} Before/after ${signed(s.naive_lift)}, doubly robust ${signed(s.dr_lift)}, truth ${signed(s.true_lift)}.`;
  }
  if (run.kind === "benchmark") {
    return `${s.claims_supported} of ${s.claims_total} claims held. RMSE: naive ${num(s.naive_rmse, 4)}, doubly robust ${num(s.dr_rmse, 4)}.`;
  }
  if (run.kind === "sensitivity") return `${s.headline} True lift ${signed(s.true_lift)}.`;
  return s.observed === null || s.observed === undefined
    ? s.headline
    : `${s.headline} Doubly robust is within ${pct(s.dr_relative_error)} of the observed rate.`;
}

function item(run) {
  const flag = run.summary && run.summary.flag;
  return h("li", { class: "runlist__item" },
    h("div", {},
      h("h2", { class: "runlist__title" }, h("a", { href: `/runs/${run.slug}` }, run.title)),
      h("p", { class: "runlist__headline" }, headline(run)),
      h("p", { class: "runlist__meta" },
        h("span", { class: "tag" }, run.kind_label),
        flag ? flagFromLevel(flag) : null,
        run.is_public ? h("span", { class: "tag tag--current" }, "Shared by link") : null,
        h("span", {}, when(run.created_at)))),
    h("div", { class: "runlist__side" },
      h("a", { class: "btn btn--small", href: `/runs/${run.slug}` }, "Open"),
      h("a", { class: "btn btn--small btn--quiet", href: `${TOOL_PATH[run.kind]}?from=${run.slug}${run.kind === "real_log" ? "" : "&fresh=1"}` }, "Run again")));
}

function empty() {
  const filtered = state.kind || state.q;
  return h("div", { class: "empty" },
    h("h2", {}, filtered ? "No runs match these filters" : "No runs yet"),
    h("p", {}, filtered ? "Clear the filters, or try a different name." : "Run a scenario in the simulation lab and it will be kept here with its settings and seed."),
    h("div", { class: "actions" }, filtered
      ? h("button", { type: "button", class: "btn", onclick: () => { filters.reset(); state.kind = ""; state.q = ""; state.page = 1; load(); } }, "Clear filters")
      : h("a", { class: "btn btn--primary", href: "/lab" }, "Open the simulation lab")));
}

let latest = 0;

async function load() {
  const ticket = ++latest;          // if filters change mid-request, only the newest answer is shown
  list.classList.add("is-loading");
  try {
    const query = new URLSearchParams({ page: String(state.page) });
    if (state.kind) query.set("kind", state.kind);
    if (state.q) query.set("q", state.q);
    const body = await api.get(`/api/runs?${query}`);
    if (ticket !== latest) return;
    clear(list);
    status.hidden = true;
    if (!body.runs.length) {
      list.append(empty());
    } else {
      list.append(h("ul", { class: "runlist" }, body.runs.map(item)));
    }
    state.page = body.page;
    pager.hidden = body.pages <= 1;
    document.getElementById("pager-text").textContent = `Page ${body.page} of ${body.pages}, ${body.total} runs`;
    document.getElementById("pager-prev").disabled = body.page <= 1;
    document.getElementById("pager-next").disabled = body.page >= body.pages;
  } catch (error) {
    if (ticket !== latest) return;
    clear(list);
    status.hidden = false;
    status.textContent = `Saved runs could not be loaded. ${error.message}`;
  } finally {
    if (ticket === latest) list.classList.remove("is-loading");
  }
}

let timer = 0;
filters.addEventListener("input", () => {
  clearTimeout(timer);
  timer = setTimeout(() => {
    state.kind = filters.elements.kind.value;
    state.q = filters.elements.q.value.trim();
    state.page = 1;
    load();
  }, 250);
});
filters.addEventListener("submit", (event) => event.preventDefault());
document.getElementById("pager-prev").addEventListener("click", () => { state.page -= 1; load(); });
document.getElementById("pager-next").addEventListener("click", () => { state.page += 1; load(); });
load();
