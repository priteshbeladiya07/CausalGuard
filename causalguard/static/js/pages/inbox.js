// The team inbox: usage at a glance and messages from the contact form.
import { api } from "../lib/api.js";
import { clear, h, int, when } from "../lib/dom.js";
import { toast } from "../lib/toast.js";

const overview = document.getElementById("overview");
const box = document.getElementById("messages");
const status = document.getElementById("messages-status");
const pager = document.getElementById("messages-pager");
const filter = document.getElementById("status-filter");
const state = { page: 1, status: "" };
const KIND = { simulation: "lab runs", benchmark: "benchmarks", sensitivity: "Γ analyses", real_log: "real-log checks" };

async function loadOverview() {
  try {
    const o = await api.get("/api/admin/overview");
    clear(overview);
    overview.classList.remove("muted");
    const runs = Object.entries(o.runs.by_kind).map(([kind, n]) => `${int(n)} ${KIND[kind] || kind}`).join(", ");
    overview.append(h("div", { class: "stats" },
      h("div", { class: "stat" }, h("div", { class: "stat__label" }, "Accounts"), h("div", { class: "stat__value" }, int(o.users))),
      h("div", { class: "stat" }, h("div", { class: "stat__label" }, "Saved runs"), h("div", { class: "stat__value" }, int(o.runs.total)),
        h("div", { class: "stat__note" }, runs || "none yet")),
      h("div", { class: "stat" }, h("div", { class: "stat__label" }, "Shared by link"), h("div", { class: "stat__value" }, int(o.runs.shared))),
      h("div", { class: "stat" }, h("div", { class: "stat__label" }, "Uploaded logs"), h("div", { class: "stat__value" }, int(o.datasets))),
      h("div", { class: "stat" }, h("div", { class: "stat__label" }, "New messages"), h("div", { class: "stat__value" }, int(o.messages.new)),
        h("div", { class: "stat__note" }, `${int(o.messages.read)} read, ${int(o.messages.archived)} archived`)),
      h("div", { class: "stat" }, h("div", { class: "stat__label" }, "Runs in progress"), h("div", { class: "stat__value" }, int(o.jobs_active)))));
  } catch (error) {
    overview.textContent = `Usage could not be loaded. ${error.message}`;
  }
}

function card(m) {
  const act = async (label, fn) => {
    try { await fn(); toast(label); await Promise.all([load(), loadOverview()]); } catch (error) { toast(error.message, "error"); }
  };
  const button = (text, handler, quiet = true) => {
    const node = h("button", { type: "button", class: `btn btn--small${quiet ? " btn--quiet" : ""}` }, text);
    node.addEventListener("click", handler);
    return node;
  };
  const setStatus = (value, label) => () => act(label, () => api.patch(`/api/admin/messages/${m.id}`, { status: value }));
  return h("article", { class: `panel message${m.status === "new" ? " message--new" : ""}` },
    h("div", { class: "message__head" },
      h("p", {}, h("span", { class: "message__from" }, m.name), m.organization ? `, ${m.organization}` : "", " ",
        h("a", { href: `mailto:${m.email}` }, m.email)),
      h("p", { class: "small muted" }, when(m.created_at))),
    h("p", {}, h("span", { class: "tag" }, m.topic_label), " ",
      h("span", { class: `tag${m.status === "new" ? " tag--current" : ""}` }, m.status === "new" ? "New" : m.status === "read" ? "Read" : "Archived")),
    h("p", { class: "message__body" }, m.message),
    h("div", { class: "actions" },
      m.status === "new" ? button("Mark as read", setStatus("read", "Marked as read."), false) : null,
      m.status === "read" ? button("Mark as new", setStatus("new", "Marked as new.")) : null,
      m.status === "archived" ? button("Move back to read", setStatus("read", "Moved back to read."), false) : null,
      m.status !== "archived" ? button("Archive", setStatus("archived", "Archived.")) : null,
      button("Delete", () => {
        if (window.confirm(`Delete the message from ${m.name}? This cannot be undone.`)) {
          act("Message deleted.", () => api.delete(`/api/admin/messages/${m.id}`));
        }
      })));
}

let latest = 0;

async function load() {
  const ticket = ++latest;          // only the newest answer is shown if the filter changes mid-request
  box.classList.add("is-loading");
  try {
    const query = new URLSearchParams({ page: String(state.page) });
    if (state.status) query.set("status", state.status);
    const body = await api.get(`/api/admin/messages?${query}`);
    if (ticket !== latest) return;
    clear(box);
    status.hidden = true;
    if (!body.messages.length) {
      box.append(h("div", { class: "empty" }, h("h3", {}, state.status ? "No messages with this status" : "No messages yet"),
        h("p", {}, "Messages sent through the contact form appear here.")));
    } else {
      body.messages.forEach((m) => box.append(card(m)));
    }
    state.page = body.page;
    pager.hidden = body.pages <= 1;
    document.getElementById("pager-text").textContent = `Page ${body.page} of ${body.pages}, ${body.total} messages`;
    document.getElementById("pager-prev").disabled = body.page <= 1;
    document.getElementById("pager-next").disabled = body.page >= body.pages;
  } catch (error) {
    if (ticket !== latest) return;
    status.hidden = false;
    status.textContent = `Messages could not be loaded. ${error.message}`;
  } finally {
    if (ticket === latest) box.classList.remove("is-loading");
  }
}

filter.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-status]");
  if (!button) return;
  filter.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
  state.status = button.dataset.status;
  state.page = 1;
  load();
});
document.getElementById("pager-prev").addEventListener("click", () => { state.page -= 1; load(); });
document.getElementById("pager-next").addEventListener("click", () => { state.page += 1; load(); });
loadOverview();
load();
