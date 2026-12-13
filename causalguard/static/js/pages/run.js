// A saved run on its own page.
import { api } from "../lib/api.js";
import { pageData } from "../lib/dom.js";
import { renderRun } from "../report/index.js";

const { slug } = pageData();
const status = document.getElementById("run-status");
const report = document.getElementById("run-report");
const missing = document.getElementById("run-missing");

async function load() {
  try {
    const run = (await api.get(`/api/runs/${encodeURIComponent(slug)}`)).run;
    status.hidden = true;
    document.title = `${run.title} – CausalGuard`;
    renderRun(report, run, {
      pageHeading: true,
      onRenamed: (saved) => { document.title = `${saved.title} – CausalGuard`; },
    });
  } catch (error) {
    status.hidden = true;
    if (error.status === 404) {
      missing.hidden = false;
    } else {
      status.hidden = false;
      status.textContent = `The run could not be loaded. ${error.message}`;
    }
  }
}

load();
