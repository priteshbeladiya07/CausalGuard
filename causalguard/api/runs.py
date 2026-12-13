"""Runs and jobs: queue an engine run, follow its progress, then read, share, export or delete it."""
from __future__ import annotations

import csv
import io
import json
import math
import random

from flask import Response, current_app, jsonify, request, session

from ..db import get_db, utcnow
from ..engine import params
from ..engine.simulation import run_simulation
from ..jobs import ACTIVE, KINDS, fail_interrupted_jobs, job_payload
from ..security import ApiError, current_user, invalid, owner_filter, rate_limit, visitor_token
from . import api, json_body
from .accounts import text

PER_PAGE = 20
KIND_LABELS = {"simulation": "Lab run", "benchmark": "Benchmark", "sensitivity": "Γ sensitivity",
               "real_log": "Real-log check"}


# ----------------------------------------------------------------------------- helpers
def runner():
    return current_app.extensions["causalguard_jobs"]


def is_owner(row) -> bool:
    user = current_user()
    if user is not None:
        return row["user_id"] == user["id"]
    return row["user_id"] is None and row["owner_session"] is not None and \
        row["owner_session"] == session.get("visitor")


def find_run(slug: str, *, for_write: bool = False):
    """Fetch a run the requester may see. Unknown and forbidden look the same: not found."""
    row = get_db().execute("SELECT * FROM runs WHERE slug = ?", (slug,)).fetchone()
    if row is None:
        raise ApiError(404, "not_found", "This run does not exist or is private.")
    owned = is_owner(row)
    if not owned and (for_write or not row["is_public"]):
        raise ApiError(404, "not_found", "This run does not exist or is private.")
    return row, owned


def run_summary(row, owned: bool = True) -> dict:
    return {
        "slug": row["slug"], "kind": row["kind"], "kind_label": KIND_LABELS[row["kind"]],
        "title": row["title"], "notes": row["notes"], "is_public": bool(row["is_public"]),
        "summary": json.loads(row["summary_json"]), "elapsed_ms": row["elapsed_ms"],
        "created_at": row["created_at"], "updated_at": row["updated_at"], "owned": owned,
    }


def settings_for(kind: str, config: dict) -> list:
    """The run's settings as labelled text, in form order, for display beside the results."""
    out = []
    for p in params.PARAM_SETS[kind]:
        if p.key not in config:
            continue
        if p.show_if and str(config.get(p.show_if[0])) not in p.show_if[1]:
            continue
        value = config[p.key]
        if p.kind == "choice":
            key = f"{value:.2f}" if isinstance(value, float) else str(value)
            shown = dict(p.choices).get(key, str(value))
        elif p.key == "clip" and float(value) == 0:
            shown = "Automatic (square root of the logged rounds)"       # 0 is the setting, not a threshold of zero
        elif isinstance(value, float) and not value.is_integer():
            shown = f"{value:g}"
        else:
            shown = f"{int(value):,}" if p.key != "seed" else str(int(value))
        out.append({"key": p.key, "group": p.group, "label": p.label, "value": shown})
    return out


def default_title(kind: str, config: dict, labels: dict | None = None) -> str:
    if kind == "simulation":
        what = "Closed loop" if config["mode"] == "closed_loop" else "One change"
        return f"{what}, seed {config['seed']}"
    if kind == "benchmark":
        return f"Benchmark, {config['n_seeds']} seeds × {config['n_deployments']} rounds"
    if kind == "sensitivity":
        return f"Γ sensitivity, seed {config['seed']}"
    labels = labels or {}
    return f"{labels.get('logged', 'Logged data')} evaluated as {labels.get('target', 'a new policy')}"


def _dataset_for_run(slug, role: str, required: bool):
    """Look up a dataset the requester may use: their own, or a built-in demo."""
    if not slug:
        if required:
            raise invalid({role: "Choose a log."})
        return None
    user = current_user()
    row = get_db().execute("SELECT * FROM datasets WHERE slug = ?", (str(slug),)).fetchone()
    if row is None or not (row["is_demo"] or (user is not None and row["user_id"] == user["id"])):
        raise invalid({role: "This log is no longer available. Choose another."})
    return row


# ----------------------------------------------------------------------------- queue a run
@api.post("/runs")
@rate_limit("runs", 40, 600)
def create_run():
    data = json_body()
    kind = data.get("kind")
    if kind not in KINDS:
        raise invalid({"kind": "Choose one of: " + ", ".join(KINDS) + "."})
    raw = data.get("config") if isinstance(data.get("config"), dict) else {}
    config, errors = params.validate(kind, raw)
    if errors:
        raise invalid(errors, "Some settings are out of range.")

    extra, labels = {}, {}
    if kind == "real_log":
        logged = _dataset_for_run(raw.get("logged_dataset"), "logged_dataset", required=True)
        needs_reference = config["target_policy"] == "reference"
        reference = _dataset_for_run(raw.get("reference_dataset"), "reference_dataset", required=needs_reference)
        if reference is not None and reference["slug"] == logged["slug"]:
            raise invalid({"reference_dataset": "Choose a different log from the one being evaluated."})
        config["logged_dataset"] = logged["slug"]
        config["reference_dataset"] = reference["slug"] if reference is not None else None
        labels = {"logged": logged["name"], "reference": reference["name"] if reference is not None else None,
                  "target": ("uniform random" if config["target_policy"] == "uniform"
                             else f"the policy behind {reference['name']}"),
                  # A run on a built-in synthetic log is a format/plumbing test, and its report says so.
                  "plumbing_test": bool(logged["is_demo"] or (reference is not None and reference["is_demo"]))}
        extra = {"logged_storage": logged["storage_name"],
                 "reference_storage": reference["storage_name"] if reference is not None else None,
                 "labels": labels}

    db = get_db()
    clause, owner_args = owner_filter()
    placeholders = ",".join("?" * len(ACTIVE))
    active = db.execute(f"SELECT COUNT(*) FROM jobs WHERE {clause} AND status IN ({placeholders})",
                        (*owner_args, *ACTIVE)).fetchone()[0]
    if active >= current_app.config["MAX_ACTIVE_JOBS_PER_OWNER"]:
        raise ApiError(429, "too_many_runs", "You already have runs in progress. Wait for one to finish "
                                             "or cancel it.")
    queued = db.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0]
    if queued >= current_app.config["MAX_QUEUED_JOBS"]:
        raise ApiError(503, "queue_full", "The queue is full right now. Try again in a minute.")

    title = text(data.get("title"), 120) or default_title(kind, config, labels)
    user = current_user()
    job_id = runner().submit(kind=kind, config=config, title=title, user_id=user["id"] if user else None,
                             owner_session=None if user else visitor_token(), extra=extra)
    row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return jsonify({"job": job_payload(row)}), 202


def _find_job(job_id: str):
    clause, owner_args = owner_filter()
    row = get_db().execute(f"SELECT * FROM jobs WHERE id = ? AND {clause}", (job_id, *owner_args)).fetchone()
    if row is None:
        raise ApiError(404, "not_found", "This run is not in the queue.")
    return row


@api.get("/jobs/<job_id>")
def get_job(job_id: str):
    row = _find_job(job_id)
    if row["status"] == "running":
        # A worker that died mid-run would otherwise leave the progress bar waiting forever.
        if fail_interrupted_jobs(current_app.config["DATABASE"], current_app.config["JOB_STALE_SECONDS"]):
            row = _find_job(job_id)
    return jsonify({"job": job_payload(row)})


@api.post("/jobs/<job_id>/cancel")
def cancel_job(job_id: str):
    row = _find_job(job_id)
    if row["status"] in ACTIVE:
        get_db().execute("UPDATE jobs SET cancel_requested = 1, message = 'Cancelling' WHERE id = ?", (job_id,))
        row = _find_job(job_id)
    return jsonify({"job": job_payload(row)})


# ----------------------------------------------------------------------------- the hero's live check
@api.post("/quick-check")
@rate_limit("quick-check", 40, 60)
def quick_check():
    """A small lab run answered straight away, for the home page.

    Uses the 'drift makes it look like a win' scenario on a fresh or given seed.
    Nothing is saved.
    """
    data = request.get_json(silent=True) or {}
    seed = data.get("seed")
    if seed is None or seed == "":
        seed = random.SystemRandom().randrange(1, 1_000_000)
    preset = next(p for p in params.SIMULATION_PRESETS if p["id"] == "drift-trap")
    config, errors = params.validate("simulation", {**params.defaults("simulation"), **preset["values"],
                                                    "seed": seed, "n_bootstrap": 300})
    if errors:
        raise invalid(errors)
    result = run_simulation(config)
    r = result["rounds"][0]
    keep = ("key", "label", "short", "value", "low", "high", "error", "covers", "lift", "lift_low", "lift_high")
    return jsonify({
        "seed": config["seed"], "preset": preset["id"], "n_rounds": config["n_rounds"],
        "truth": r["truth"], "observed": r["observed"],
        "estimates": [{k: e[k] for k in keep} for e in r["estimates"]],
        "verdict": r["verdict"], "flag": r["diagnostics"]["flag"],
        "ess_ratio": r["diagnostics"]["ess_ratio"], "elapsed_ms": result["elapsed_ms"],
    })


# ----------------------------------------------------------------------------- saved runs
@api.get("/runs")
def list_runs():
    clause, args = owner_filter()
    where, values = [clause], list(args)
    kind = request.args.get("kind", "")
    if kind in KINDS:
        where.append("kind = ?")
        values.append(kind)
    query = text(request.args.get("q", ""), 80)
    if query:
        where.append("title LIKE ? ESCAPE '\\'")
        values.append("%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1
    db = get_db()
    condition = " AND ".join(where)
    total = db.execute(f"SELECT COUNT(*) FROM runs WHERE {condition}", values).fetchone()[0]
    pages = max(1, math.ceil(total / PER_PAGE))
    page = min(page, pages)
    rows = db.execute(
        f"SELECT * FROM runs WHERE {condition} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
        (*values, PER_PAGE, (page - 1) * PER_PAGE)).fetchall()
    return jsonify({"runs": [run_summary(r) for r in rows], "page": page, "pages": pages, "total": total,
                    "signed_in": current_user() is not None})


@api.get("/runs/<slug>")
def get_run(slug: str):
    row, owned = find_run(slug)
    payload = run_summary(row, owned)
    payload["config"] = json.loads(row["config_json"])
    payload["settings"] = settings_for(row["kind"], payload["config"])
    payload["result"] = json.loads(row["result_json"])
    return jsonify({"run": payload})


@api.patch("/runs/<slug>")
def update_run(slug: str):
    row, _ = find_run(slug, for_write=True)
    data = json_body()
    updates, values, errors = [], [], {}
    if "title" in data:
        title = text(data.get("title"), 120)
        if len(title) < 2:
            errors["title"] = "Give the run a name of at least two characters."
        updates.append("title = ?")
        values.append(title)
    if "notes" in data:
        updates.append("notes = ?")
        values.append(text(data.get("notes"), 4000))
    if "is_public" in data:
        if not isinstance(data["is_public"], bool):
            errors["is_public"] = "Send true or false."
        updates.append("is_public = ?")
        values.append(1 if data["is_public"] else 0)
    if errors:
        raise invalid(errors)
    if updates:
        get_db().execute(f"UPDATE runs SET {', '.join(updates)}, updated_at = ? WHERE id = ?",
                         (*values, utcnow(), row["id"]))
    row, owned = find_run(slug)
    return jsonify({"run": run_summary(row, owned)})


@api.delete("/runs/<slug>")
def delete_run(slug: str):
    row, _ = find_run(slug, for_write=True)
    get_db().execute("DELETE FROM runs WHERE id = ?", (row["id"],))
    return jsonify({"ok": True})


# ----------------------------------------------------------------------------- exports
def _download(body: str, filename: str, mimetype: str) -> Response:
    response = Response(body, mimetype=mimetype)
    response.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


@api.get("/runs/<slug>/export.json")
def export_json(slug: str):
    row, _ = find_run(slug)
    payload = {"title": row["title"], "kind": row["kind"], "created_at": row["created_at"],
               "notes": row["notes"], "config": json.loads(row["config_json"]),
               "result": json.loads(row["result_json"])}
    return _download(json.dumps(payload, indent=2, ensure_ascii=False), f"causalguard-{slug}.json",
                     "application/json")


@api.get("/runs/<slug>/export.csv")
def export_csv(slug: str):
    row, _ = find_run(slug)
    header, rows = csv_table(row["kind"], json.loads(row["result_json"]))
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    return _download(buffer.getvalue(), f"causalguard-{slug}.csv", "text/csv")


def csv_table(kind: str, result: dict):
    """The main table of a run, flattened for a spreadsheet."""
    if kind == "simulation":
        header = ["round", "estimator", "estimate", "ci_low", "ci_high", "true_value", "error",
                  "relative_error", "interval_covers_truth", "lift", "lift_low", "lift_high", "true_lift",
                  "effective_sample_size", "ess_ratio", "clipped_share", "reliability_flag"]
        rows = []
        for r in result["rounds"]:
            d = r["diagnostics"]
            for e in r["estimates"]:
                rows.append([r["round"], e["label"], e["value"], e["low"], e["high"], r["truth"]["target"],
                             e["error"], e["relative_error"], e["covers"], e["lift"], e["lift_low"],
                             e["lift_high"], r["truth"]["lift"], d["ess"], d["ess_ratio"], d["clipped_share"],
                             d["flag"]["level"]])
        return header, rows
    if kind == "benchmark":
        n_rounds = result["n_rounds"]
        header = ["estimator", "rmse", "bias", "mean_relative_error", "interval_coverage", "mean_interval_width",
                  "spearman_rank_correlation", "picks_best_policy_rate", "failure_rate"] + \
                 [f"rmse_round_{i + 1}" for i in range(n_rounds)]
        rows = [[e["label"], e["rmse"], e["bias"], e["mean_relative_error"], e["coverage"], e["mean_width"],
                 e["spearman"], e["picks_winner"], e["failure_rate"], *e["rmse_by_round"]]
                for e in result["estimators"]]
        # The intervals, after the columns the file always had. Runs saved before they were stored leave them blank.
        intervals = (("rmse_ci", "rmse"), ("coverage_ci", "interval_coverage"), ("failure_ci", "failure_rate"),
                     ("spearman_ci", "spearman"), ("picks_winner_ci", "picks_best_policy"))
        for key, name in intervals:
            header += [f"{name}_ci_low", f"{name}_ci_high"]
        for row, e in zip(rows, result["estimators"]):
            for key, _ in intervals:
                low, high = e.get(key) or (None, None)
                row += [low, high]
        return header, rows
    if kind == "sensitivity":
        header = ["gamma", "lower_bound", "upper_bound", "lower_bound_ci", "upper_bound_ci", "lift_lower_bound",
                  "lift_upper_bound", "true_value", "true_lift"]
        rows = [[c["gamma"], c["lower"], c["upper"], c["lower_ci"], c["upper_ci"], c["lift_lower"],
                 c["lift_upper"], result["truth"]["target"], result["truth"]["lift"]] for c in result["curve"]]
        return header, rows
    header = ["estimator", "estimate", "ci_low", "ci_high", "observed_click_rate", "error", "relative_error",
              "consistent_with_observed", "effective_sample_size", "reliability_flag"]
    observed = result["observed"]["value"] if result.get("observed") else None
    d = result["diagnostics"]
    rows = [[e["label"], e["value"], e["low"], e["high"], observed, e["error"], e["relative_error"],
             e["consistent"], d["ess"], d["flag"]["level"]] for e in result["estimates"]]
    return header, rows
