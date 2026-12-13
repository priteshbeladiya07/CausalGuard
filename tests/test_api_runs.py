"""Queueing runs, following jobs, and reading, sharing, exporting and deleting saved runs."""
import json
import time

import pytest

from tests.conftest import SMALL_SIM, ApiClient, make_app


def error(response):
    return response.get_json()["error"]


def test_a_lab_run_is_queued_saved_and_readable(client):
    response, slug = client.run(config=SMALL_SIM)
    assert response.status_code == 202
    job = response.get_json()["job"]
    assert job["status"] == "succeeded" and job["progress"] == 1 and slug
    assert [s["key"] for s in job["stages"]] == ["world", "gate", "estimate", "bootstrap", "evaluate"]

    run = client.get(f"/api/runs/{slug}").get_json()["run"]
    assert run["kind"] == "simulation" and run["owned"] is True and run["is_public"] is False
    assert run["config"]["n_rounds"] == 1000 and run["title"] == "One change, seed 2026"
    first = run["result"]["rounds"][0]
    assert [e["key"] for e in first["estimates"]] == ["naive", "dm", "ipw", "snipw", "dr", "dros"]
    assert run["summary"]["headline"] == first["verdict"]["headline"]
    assert client.get(f"/api/jobs/{job['id']}").get_json()["job"]["run_slug"] == slug


def test_out_of_range_settings_are_rejected_field_by_field(client):
    response, slug = client.run(config={"n_rounds": 7, "drift": "lots"})
    assert response.status_code == 422 and slug is None
    assert set(error(response)["fields"]) == {"n_rounds", "drift"}
    assert client.run(kind="teleport")[0].status_code == 422
    assert client.http.post("/api/runs", data="not json", headers={"X-CSRF-Token": client.token}).status_code == 400


def test_a_visitors_runs_are_private_until_shared(client, other):
    _, slug = client.run(config=SMALL_SIM)
    assert other.get(f"/api/runs/{slug}").status_code == 404
    assert other.patch(f"/api/runs/{slug}", {"title": "Mine now"}).status_code == 404
    assert other.delete(f"/api/runs/{slug}").status_code == 404

    shared = client.patch(f"/api/runs/{slug}", {"is_public": True, "title": "Drift trap", "notes": "For the demo."})
    assert shared.get_json()["run"]["is_public"] is True
    seen = other.get(f"/api/runs/{slug}").get_json()["run"]
    assert seen["title"] == "Drift trap" and seen["notes"] == "For the demo." and seen["owned"] is False
    assert other.patch(f"/api/runs/{slug}", {"title": "Mine now"}).status_code == 404     # shared is read-only
    assert other.get("/api/runs").get_json()["total"] == 0

    assert client.patch(f"/api/runs/{slug}", {"is_public": False}).status_code == 200
    assert other.get(f"/api/runs/{slug}").status_code == 404


def test_run_edits_are_validated(client):
    _, slug = client.run(config=SMALL_SIM)
    assert "title" in error(client.patch(f"/api/runs/{slug}", {"title": " "}))["fields"]
    assert "is_public" in error(client.patch(f"/api/runs/{slug}", {"is_public": "yes"}))["fields"]


def test_runs_made_before_signing_up_follow_the_visitor_into_their_account(client, other):
    _, slug = client.run(config=SMALL_SIM)
    registered = client.register().get_json()
    assert registered["claimed_runs"] == 1
    listing = client.get("/api/runs").get_json()
    assert listing["total"] == 1 and listing["runs"][0]["slug"] == slug and listing["signed_in"] is True
    # The same account on another device sees it too.
    other.login()
    assert other.get(f"/api/runs/{slug}").get_json()["run"]["owned"] is True


def test_runs_can_be_listed_filtered_searched_and_deleted(client):
    client.register()
    _, first = client.run(config=SMALL_SIM, title="Alpha scenario")
    _, second = client.run(config={**SMALL_SIM, "seed": 5}, title="Beta 100%")
    _, third = client.run(kind="sensitivity", config={"n_rounds": 1000, "n_bootstrap": 100})
    everything = client.get("/api/runs").get_json()
    assert everything["total"] == 3 and everything["pages"] == 1
    assert [r["slug"] for r in everything["runs"]] == [third, second, first]          # newest first
    assert client.get("/api/runs?kind=sensitivity").get_json()["total"] == 1
    assert [r["slug"] for r in client.get("/api/runs?q=alpha").get_json()["runs"]] == [first]
    assert [r["slug"] for r in client.get("/api/runs?q=100%25").get_json()["runs"]] == [second]   # % is literal
    assert client.get("/api/runs?page=99").get_json()["page"] == 1

    assert client.delete(f"/api/runs/{first}").status_code == 200
    assert client.get(f"/api/runs/{first}").status_code == 404
    assert client.get("/api/runs").get_json()["total"] == 2


def test_exports_carry_the_run(client):
    _, slug = client.run(config=SMALL_SIM)
    as_json = client.get(f"/api/runs/{slug}/export.json")
    assert as_json.headers["Content-Disposition"].endswith(f'causalguard-{slug}.json"')
    assert json.loads(as_json.data)["result"]["kind"] == "simulation"
    as_csv = client.get(f"/api/runs/{slug}/export.csv")
    lines = as_csv.data.decode().strip().splitlines()
    assert lines[0].startswith("round,estimator,estimate,ci_low,ci_high,true_value")
    assert len(lines) == 1 + 6 and lines[1].startswith("1,Naive before/after,")


@pytest.mark.parametrize("kind, config, check", [
    ("benchmark", {"n_seeds": 5, "n_deployments": 2, "n_rounds": 1000, "n_bootstrap": 100},
     lambda r: len(r["estimators"]) == 6 and len(r["claims"]) == 3 and r["n_cells"] == 10),
    ("sensitivity", {"n_rounds": 1000, "n_bootstrap": 100},
     lambda r: r["curve"][0]["gamma"] == 1.0 and len(r["planted"]["checks"]) == 3),
])
def test_other_tools_run_through_the_same_queue(client, kind, config, check):
    response, slug = client.run(kind=kind, config=config)
    assert response.status_code == 202 and slug
    run = client.get(f"/api/runs/{slug}").get_json()["run"]
    assert run["kind"] == kind and check(run["result"])
    csv_lines = client.get(f"/api/runs/{slug}/export.csv").data.decode().strip().splitlines()
    assert len(csv_lines) > 2


def test_quick_check_answers_immediately_and_saves_nothing(client):
    body = client.post("/api/quick-check", {"seed": 11}).get_json()
    assert body["seed"] == 11 and len(body["estimates"]) == 6
    assert body["verdict"]["headline"] and body["truth"]["target"] > 0
    assert client.post("/api/quick-check", {"seed": 11}).get_json()["estimates"] == body["estimates"]
    fresh = client.post("/api/quick-check", {}).get_json()
    assert 1 <= fresh["seed"] < 1_000_000
    assert client.get("/api/runs").get_json()["total"] == 0
    assert client.post("/api/quick-check", {"seed": -4}).status_code == 422


def test_jobs_belong_to_whoever_queued_them(client, other):
    response, _ = client.run(config=SMALL_SIM)
    job_id = response.get_json()["job"]["id"]
    assert other.get(f"/api/jobs/{job_id}").status_code == 404
    assert other.post(f"/api/jobs/{job_id}/cancel").status_code == 404
    assert client.post(f"/api/jobs/{job_id}/cancel").get_json()["job"]["status"] == "succeeded"   # nothing to cancel


def wait_for(client, job_id, statuses, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").get_json()["job"]
        if job["status"] in statuses:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job stayed {job['status']}")


def test_background_workers_report_progress_limit_concurrency_and_cancel(tmp_path):
    app = make_app(tmp_path, JOBS_INLINE=False, JOB_WORKERS=1)
    try:
        client = ApiClient(app)
        big = {"n_seeds": 40, "n_deployments": 6, "n_rounds": 5000, "n_bootstrap": 300}
        first = client.post("/api/runs", {"kind": "benchmark", "config": big})
        second = client.post("/api/runs", {"kind": "benchmark", "config": big})
        assert first.status_code == 202 and second.status_code == 202
        third = client.post("/api/runs", {"kind": "simulation", "config": SMALL_SIM})
        assert third.status_code == 429 and error(third)["code"] == "too_many_runs"

        first_id, second_id = first.get_json()["job"]["id"], second.get_json()["job"]["id"]
        running = wait_for(client, first_id, {"running"})
        assert running["stage"] == "seeds"
        assert client.get(f"/api/jobs/{second_id}").get_json()["job"]["status"] == "queued"   # one worker

        for job_id in (second_id, first_id):
            client.post(f"/api/jobs/{job_id}/cancel")
        assert wait_for(client, first_id, {"cancelled", "succeeded"})["status"] == "cancelled"
        assert wait_for(client, second_id, {"cancelled", "succeeded"})["status"] == "cancelled"
        assert client.get("/api/runs").get_json()["total"] == 0                               # nothing was saved

        response, _ = client.run(config=SMALL_SIM)                                           # the slot is free again
        job = wait_for(client, response.get_json()["job"]["id"], {"succeeded", "failed"})
        assert job["status"] == "succeeded" and job["run_slug"]
    finally:
        app.extensions["causalguard_jobs"].shutdown()


def test_jobs_left_running_by_a_restart_are_marked_failed(tmp_path):
    from causalguard.db import connection, utcnow
    app = make_app(tmp_path)
    with connection(app.config["DATABASE"]) as conn:
        conn.execute("INSERT INTO jobs (id, kind, title, config_json, status, owner_session, created_at) "
                     "VALUES ('ghost', 'simulation', 'Ghost', '{}', 'running', 'someone', ?)", (utcnow(),))
    make_app(tmp_path)                       # the server starts again
    with connection(app.config["DATABASE"]) as conn:
        row = conn.execute("SELECT status, error FROM jobs WHERE id = 'ghost'").fetchone()
    assert row["status"] == "failed" and "server stopped" in row["error"]


def test_benchmark_csv_carries_the_intervals_after_the_columns_it_always_had(client):
    _, slug = client.run(kind="benchmark", config={"n_seeds": 5, "n_deployments": 2, "n_rounds": 1000, "n_bootstrap": 100})
    lines = client.get(f"/api/runs/{slug}/export.csv").data.decode().strip().splitlines()
    header = lines[0].split(",")
    always = ["estimator", "rmse", "bias", "mean_relative_error", "interval_coverage", "mean_interval_width",
              "spearman_rank_correlation", "picks_best_policy_rate", "failure_rate", "rmse_round_1", "rmse_round_2"]
    assert header[:len(always)] == always                       # scripts that read by position keep working
    added = header[len(always):]
    assert added == ["rmse_ci_low", "rmse_ci_high", "interval_coverage_ci_low", "interval_coverage_ci_high",
                     "failure_rate_ci_low", "failure_rate_ci_high", "spearman_ci_low", "spearman_ci_high",
                     "picks_best_policy_ci_low", "picks_best_policy_ci_high"]
    dr = next(line.split(",") for line in lines[1:] if line.startswith("Doubly robust,"))
    row = dict(zip(header, dr))
    assert float(row["interval_coverage_ci_low"]) <= float(row["interval_coverage"]) <= float(row["interval_coverage_ci_high"])
    assert float(row["rmse_ci_low"]) <= float(row["rmse"]) <= float(row["rmse_ci_high"])


def test_the_automatic_cap_is_not_shown_as_a_threshold_of_zero(client):
    _, slug = client.run(kind="simulation", config={"n_rounds": 1000, "n_bootstrap": 100})
    settings = {s["key"]: s["value"] for s in client.get(f"/api/runs/{slug}").get_json()["run"]["settings"]}
    assert settings["clip"] == "Automatic (square root of the logged rounds)"
    _, slug = client.run(kind="simulation", config={"n_rounds": 1000, "n_bootstrap": 100, "clip": 20})
    settings = {s["key"]: s["value"] for s in client.get(f"/api/runs/{slug}").get_json()["run"]["settings"]}
    assert settings["clip"] == "20"
