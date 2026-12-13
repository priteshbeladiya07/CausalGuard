// The real-logs page: choose which logs to evaluate, upload new ones, delete old ones.
import { api } from "../lib/api.js";
import { clear, h, int, num, digitsFor, when } from "../lib/dom.js";
import { busy, clearErrors, showErrors } from "../lib/forms.js";
import { toast } from "../lib/toast.js";

export async function setup({ form }) {
  const logged = form.elements.logged_dataset;
  const reference = form.elements.reference_dataset;
  const list = document.getElementById("datasets-list");
  const status = document.getElementById("datasets-status");
  const uploadForm = document.getElementById("upload-form");
  let datasets = [];
  let wanted = {};

  const label = (d) => `${d.name} (${int(d.stats.rows)} rounds)`;

  function fillSelects() {
    const keep = { logged: wanted.logged || logged.value, reference: wanted.reference ?? reference.value };
    clear(logged);
    clear(reference);
    reference.append(h("option", { value: "" }, "None"));
    for (const d of datasets) {
      logged.append(h("option", { value: d.slug }, label(d)));
      reference.append(h("option", { value: d.slug }, label(d)));
    }
    const slugs = datasets.map((d) => d.slug);
    const demo = (policy) => datasets.find((d) => d.is_demo && d.policy === policy);
    logged.value = slugs.includes(keep.logged) ? keep.logged : (demo("bts-like") || datasets[0] || {}).slug || "";
    if (keep.reference === "" && wanted.reference !== undefined) reference.value = "";
    else reference.value = slugs.includes(keep.reference) ? keep.reference : (demo("random") || {}).slug || "";
    wanted = {};
  }

  function drawList() {
    clear(list);
    if (!datasets.length) {
      status.textContent = "No logs yet.";
      status.hidden = false;
      return;
    }
    status.hidden = true;
    const rows = datasets.map((d) => {
      const remove = d.owned ? h("button", { type: "button", class: "btn btn--small btn--quiet", "aria-label": `Delete ${d.name}` }, "Delete") : null;
      if (remove) remove.addEventListener("click", () => confirmDelete(d));
      return h("tr", {},
        h("th", { scope: "row" }, d.name,
          h("span", { class: "sub" }, d.is_demo ? "Built in for the format/plumbing test. Synthetic, in Open Bandit layout" : `${d.original_filename || "Uploaded"}, ${when(d.created_at)}`)),
        h("td", {}, [d.policy, d.campaign].filter(Boolean).join(", ") || "not given"),
        h("td", { class: "num" }, int(d.stats.rows)),
        h("td", { class: "num" }, int(d.stats.n_actions)),
        h("td", { class: "num" }, num(d.stats.reward_mean, digitsFor(d.stats.reward_mean))),
        h("td", {}, remove));
    });
    list.append(h("div", { class: "table-scroll" }, h("table", { class: "table" },
      h("caption", { class: "visually-hidden" }, "Logs available to evaluate"),
      h("thead", {}, h("tr", {},
        h("th", { scope: "col" }, "Log"), h("th", { scope: "col" }, "Policy, campaign"),
        h("th", { scope: "col", class: "num" }, "Rounds"), h("th", { scope: "col", class: "num" }, "Items"),
        h("th", { scope: "col", class: "num" }, "Average reward"), h("th", { scope: "col" }, h("span", { class: "visually-hidden" }, "Actions")))),
      h("tbody", {}, rows))));
  }

  function confirmDelete(d) {
    const dialog = h("dialog", { class: "dialog" });
    const confirm = h("button", { type: "button", class: "btn btn--danger" }, "Delete this log");
    confirm.addEventListener("click", async () => {
      const done = busy(confirm, "Deleting");
      try {
        await api.delete(`/api/datasets/${d.slug}`);
        dialog.close();
        toast("Log deleted.");
        await load();
      } catch (error) { done(); toast(error.message, "error"); }
    });
    dialog.append(h("h2", {}, "Delete this log?"),
      h("p", {}, `“${d.name}” will be removed from your account. Runs already made from it are kept.`),
      h("div", { class: "actions" }, confirm, h("button", { type: "button", class: "btn btn--quiet", onclick: () => dialog.close() }, "Keep it")));
    dialog.addEventListener("close", () => dialog.remove());
    document.body.append(dialog);
    dialog.showModal();
  }

  async function load() {
    try {
      const body = await api.get("/api/datasets");
      datasets = body.datasets;
      const limit = document.getElementById("upload-limit");
      if (limit) limit.textContent = String(body.max_upload_mb);
      fillSelects();
      drawList();
    } catch (error) {
      status.hidden = false;
      status.textContent = `The logs could not be loaded. ${error.message}`;
    }
  }

  if (uploadForm) {
    uploadForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      clearErrors(uploadForm);
      const file = uploadForm.elements.file.files[0];
      if (!file) { showErrors(uploadForm, { file: "Choose a CSV file to upload." }); return; }
      if (!/\.csv$/i.test(file.name)) { showErrors(uploadForm, { file: "Upload a .csv file." }); return; }
      const limitMb = Number(document.getElementById("upload-limit")?.textContent) || 48;
      if (file.size > limitMb * 1024 * 1024) {
        showErrors(uploadForm, { file: `The file is larger than the ${limitMb} MB limit. Upload a sample of the rows.` });
        return;
      }
      const submit = uploadForm.querySelector('button[type="submit"]');
      const done = busy(submit, "Uploading and checking");
      try {
        const body = await api.upload("/api/datasets", new FormData(uploadForm));
        uploadForm.reset();
        toast(`“${body.dataset.name}” is ready: ${int(body.dataset.stats.rows)} rounds, ${int(body.dataset.stats.n_actions)} items.`);
        wanted = { logged: body.dataset.slug };
        await load();
      } catch (error) {
        showErrors(uploadForm, error.fields, error.message);
      } finally {
        done();
      }
    });
  }

  await load();

  return {
    /** Add the chosen logs to the run's config, or say why they cannot be used. */
    collect(config, errors) {
      if (!logged.value) errors.logged_dataset = "Choose the logged data to evaluate.";
      config.logged_dataset = logged.value;
      config.reference_dataset = reference.value;
      if (config.target_policy === "reference" && !reference.value) {
        errors.reference_dataset = "Choose a reference log, or evaluate uniform random instead.";
      } else if (reference.value && reference.value === logged.value) {
        errors.reference_dataset = "Choose a different log from the one being evaluated.";
      }
    },
    restore(config) {
      wanted = { logged: config.logged_dataset, reference: config.reference_dataset || "" };
      fillSelects();
    },
  };
}
