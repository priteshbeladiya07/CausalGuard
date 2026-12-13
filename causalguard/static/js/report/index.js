// A saved run, rendered: header, actions (share, export, re-run, delete) and the tool-specific report.
import { api } from "../lib/api.js";
import { clear, duration, h, icon, when } from "../lib/dom.js";
import { busy, showErrors } from "../lib/forms.js";
import { toast } from "../lib/toast.js";
import { settingsList } from "./common.js";
import { renderBenchmark } from "./benchmark.js";
import { renderRealLog } from "./reallog.js";
import { renderSensitivity } from "./sensitivity.js";
import { renderSimulation } from "./simulation.js";

const RENDERERS = { simulation: renderSimulation, benchmark: renderBenchmark, sensitivity: renderSensitivity, real_log: renderRealLog };
export const TOOL_PATH = { simulation: "/lab", benchmark: "/benchmark", sensitivity: "/sensitivity", real_log: "/real-logs" };

function shareBox(run, refresh) {
  const url = `${window.location.origin}/runs/${run.slug}`;
  const box = h("div", { class: "share", hidden: true });
  const render = () => {
    clear(box);
    if (!run.is_public) {
      const start = h("button", { type: "button", class: "btn btn--small btn--primary" }, "Create a share link");
      start.addEventListener("click", async () => {
        const done = busy(start, "Creating the link");
        try {
          run.is_public = (await api.patch(`/api/runs/${run.slug}`, { is_public: true })).run.is_public;
          toast("Share link created.");
          render();
          refresh();
        } catch (error) { done(); toast(error.message, "error"); }
      });
      box.append(h("p", { class: "small" }, "This run is private. A share link lets anyone who has it view the run, without signing in. They cannot change it."), start);
      return;
    }
    const field = h("input", { class: "input", type: "text", readonly: true, value: url, "aria-label": "Share link" });
    const copy = h("button", { type: "button", class: "btn btn--small" }, "Copy link");
    copy.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(url); toast("Link copied."); } catch (_denied) { field.select(); toast("Select the link and copy it."); }
    });
    const stop = h("button", { type: "button", class: "btn btn--small btn--quiet" }, "Stop sharing");
    stop.addEventListener("click", async () => {
      const done = busy(stop, "Stopping");
      try {
        run.is_public = (await api.patch(`/api/runs/${run.slug}`, { is_public: false })).run.is_public;
        toast("Sharing stopped. The link no longer works.");
        render();
        refresh();
      } catch (error) { done(); toast(error.message, "error"); }
    });
    box.append(h("p", { class: "small" }, "Anyone with this link can view the run."), h("div", { class: "input-row" }, field, copy), stop);
  };
  render();
  return box;
}

function editDialog(run, onSaved) {
  const dialog = h("dialog", { class: "dialog" });
  const form = h("form", { novalidate: true },
    h("h2", {}, "Rename this run"),
    h("p", { class: "notice notice--error", "data-form-error": "", hidden: true, tabindex: "-1" }),
    h("div", { class: "field", dataset: { field: "title" } },
      h("label", { class: "field__label", for: "edit-title" }, "Name"),
      h("input", { class: "input", id: "edit-title", name: "title", maxlength: 120, value: run.title }),
      h("p", { class: "field__error", hidden: true })),
    h("div", { class: "field", dataset: { field: "notes" } },
      h("label", { class: "field__label", for: "edit-notes" }, "Notes ", h("span", { class: "field__optional" }, "(optional)")),
      h("textarea", { class: "textarea", id: "edit-notes", name: "notes", maxlength: 4000 }, run.notes || ""),
      h("p", { class: "field__error", hidden: true })),
    h("div", { class: "actions" },
      h("button", { type: "submit", class: "btn btn--primary" }, "Save changes"),
      h("button", { type: "button", class: "btn btn--quiet", onclick: () => dialog.close() }, "Cancel")));
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const submit = form.querySelector('button[type="submit"]');
    const done = busy(submit, "Saving");
    try {
      const saved = (await api.patch(`/api/runs/${run.slug}`, { title: form.title.value, notes: form.notes.value })).run;
      dialog.close();
      toast("Changes saved.");
      onSaved(saved);
    } catch (error) {
      done();
      showErrors(form, error.fields, error.message);
    }
  });
  dialog.append(form);
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
}

function deleteDialog(run, onDeleted) {
  const dialog = h("dialog", { class: "dialog" });
  const confirm = h("button", { type: "button", class: "btn btn--danger" }, "Delete this run");
  confirm.addEventListener("click", async () => {
    const done = busy(confirm, "Deleting");
    try {
      await api.delete(`/api/runs/${run.slug}`);
      dialog.close();
      toast("Run deleted.");
      onDeleted();
    } catch (error) { done(); toast(error.message, "error"); }
  });
  dialog.append(
    h("h2", {}, "Delete this run?"),
    h("p", {}, `“${run.title}” and its results will be removed. `, run.is_public ? "Its share link will stop working. " : "", "This cannot be undone."),
    h("div", { class: "actions" }, confirm, h("button", { type: "button", class: "btn btn--quiet", onclick: () => dialog.close() }, "Keep it")));
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
}

/**
 * Render a run into `container`.
 * options.onDeleted is called after the owner deletes it; options.linkToPage adds a link to the run's own page;
 * options.pageHeading makes the title the page's h1.
 */
export function renderRun(container, run, options = {}) {
  clear(container);
  const header = h("header", { class: "report__head" });
  // On the run's own page the title is the page heading; inside a tool it sits under the tool's.
  const title = h(options.pageHeading ? "h1" : "h2", { class: "report__title" }, run.title);
  const notes = h("p", { class: "report__notes", hidden: !run.notes }, run.notes);
  const meta = h("p", { class: "report__meta muted small" });
  const drawMeta = () => {
    clear(meta);
    meta.append(`${run.kind_label}. Run ${when(run.created_at)}`, run.elapsed_ms ? ` in ${duration(run.elapsed_ms)}. ` : ". ",
      run.owned ? (run.is_public ? "Shared by link." : "Private to you.") : "Shared with you by its owner.");
  };
  drawMeta();

  const actions = h("div", { class: "report__actions actions" });
  const again = h("a", { class: "btn btn--small", href: `${TOOL_PATH[run.kind]}?from=${encodeURIComponent(run.slug)}${run.kind === "real_log" ? "" : "&fresh=1"}` },
    icon("refresh"), run.kind === "real_log" ? "Run again" : "Run again on a fresh seed");
  actions.append(again);
  let share = null;
  if (run.owned) {
    share = shareBox(run, drawMeta);
    const shareButton = h("button", { type: "button", class: "btn btn--small", "aria-expanded": "false" }, icon("link"), "Share");
    shareButton.addEventListener("click", () => {
      share.hidden = !share.hidden;
      shareButton.setAttribute("aria-expanded", String(!share.hidden));
    });
    actions.append(shareButton);
  }
  actions.append(
    h("a", { class: "btn btn--small", href: `/api/runs/${run.slug}/export.csv`, download: "" }, icon("download"), "CSV"),
    h("a", { class: "btn btn--small", href: `/api/runs/${run.slug}/export.json`, download: "" }, icon("download"), "JSON"));
  if (run.owned) {
    const rename = h("button", { type: "button", class: "btn btn--small btn--quiet" }, "Rename");
    rename.addEventListener("click", () => editDialog(run, (saved) => {
      run.title = saved.title;
      run.notes = saved.notes;
      title.textContent = saved.title;
      notes.textContent = saved.notes;
      notes.hidden = !saved.notes;
      if (options.onRenamed) options.onRenamed(saved);
    }));
    const remove = h("button", { type: "button", class: "btn btn--small btn--quiet" }, icon("trash"), "Delete");
    remove.addEventListener("click", () => deleteDialog(run, () => (options.onDeleted ? options.onDeleted() : window.location.assign("/runs"))));
    actions.append(rename, remove);
  }
  header.append(title, meta, notes, actions);
  if (share) header.append(share);
  if (options.linkToPage) {
    header.append(h("p", { class: "small" }, h("a", { href: `/runs/${run.slug}` }, "Open this run on its own page")));
  }
  container.append(header);

  const body = h("div", { class: "report__body" });
  container.append(body);
  RENDERERS[run.kind](body, run);
  const settings = settingsList(run);
  if (settings) body.append(settings);
}
