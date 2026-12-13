"""Uploading logs and running the real-log check through the API."""
import io

from causalguard.engine.real_logs import CONTRACT_TEMPLATE, demo_csv_bytes, generate_demo_logs


def error(response):
    return response.get_json()["error"]


def csv_upload(content: bytes, filename="log.csv", **fields):
    return {"file": (io.BytesIO(content), filename), **fields}


def demo_slugs(client):
    datasets = client.get("/api/datasets").get_json()["datasets"]
    return {d["policy"]: d["slug"] for d in datasets if d["is_demo"]}


def test_built_in_demo_logs_are_available_to_everyone(client):
    body = client.get("/api/datasets").get_json()
    demos = [d for d in body["datasets"] if d["is_demo"]]
    assert {d["policy"] for d in demos} == {"bts-like", "random"} and body["signed_in"] is False
    assert all("synthetic" in d["name"] and d["stats"]["layout"] == "obd" for d in demos)
    assert all(d["name"].startswith("Format/plumbing test") for d in demos)


def test_format_plumbing_run_on_the_built_in_logs_is_labelled_as_one(client):
    slugs = demo_slugs(client)
    response, slug = client.run("real_log", {"logged_dataset": slugs["bts-like"],
                                             "reference_dataset": slugs["random"], "n_bootstrap": 200})
    assert response.status_code == 202 and slug
    run = client.get(f"/api/runs/{slug}").get_json()["run"]
    rows = {e["key"]: e for e in run["result"]["estimates"]}
    assert run["result"]["observed"]["n"] == 20000
    assert rows["dr"]["consistent"] is True and rows["naive"]["consistent"] is False
    assert "evaluated as uniform random" in run["title"]
    # The saved run says what it is: synthetic files, so a test of the plumbing and not of real logs.
    assert run["title"].startswith("Format/plumbing test") and run["result"]["labels"]["plumbing_test"] is True
    assert client.get(f"/api/runs/{slug}/export.csv").data.decode().startswith("estimator,estimate")


def test_built_in_logs_from_an_older_database_take_the_new_name(app, client):
    import sqlite3

    from causalguard.api.datasets import ensure_demo_datasets

    with sqlite3.connect(app.config["DATABASE"]) as conn:
        conn.execute("UPDATE datasets SET name = 'Demo: bts-like policy (synthetic)' WHERE policy = 'bts-like'")
    ensure_demo_datasets(app.config["DATABASE"], app.config["DATA_DIR"])
    demos = [d for d in client.get("/api/datasets").get_json()["datasets"] if d["is_demo"]]
    assert len(demos) == 2 and all(d["name"].startswith("Format/plumbing test") for d in demos)


def test_real_log_check_needs_valid_distinct_logs(client):
    slugs = demo_slugs(client)
    missing, _ = client.run("real_log", {})
    assert "logged_dataset" in error(missing)["fields"]
    unknown, _ = client.run("real_log", {"logged_dataset": "nope"})
    assert "no longer available" in error(unknown)["fields"]["logged_dataset"]
    needs_reference, _ = client.run("real_log", {"logged_dataset": slugs["random"], "target_policy": "reference"})
    assert "reference_dataset" in error(needs_reference)["fields"]
    same, _ = client.run("real_log", {"logged_dataset": slugs["random"], "reference_dataset": slugs["random"]})
    assert "different log" in error(same)["fields"]["reference_dataset"]


def test_uploading_needs_an_account(client):
    response = client.upload("/api/datasets", csv_upload(CONTRACT_TEMPLATE.encode()))
    assert response.status_code == 401


def test_upload_parse_use_and_delete(client, other):
    client.register()
    frames = generate_demo_logs(n=3000, seed=11)
    uploaded = client.upload("/api/datasets", csv_upload(demo_csv_bytes(frames["bts"]), "bts_all.csv",
                                                         name="My bts sample", campaign="all", policy="bts"))
    assert uploaded.status_code == 201
    dataset = uploaded.get_json()["dataset"]
    assert dataset["name"] == "My bts sample" and dataset["campaign"] == "all" and dataset["owned"] is True
    assert dataset["stats"]["rows"] == 3000 and dataset["original_filename"] == "bts_all.csv"

    mine = [d for d in client.get("/api/datasets").get_json()["datasets"] if not d["is_demo"]]
    assert [d["slug"] for d in mine] == [dataset["slug"]]

    response, slug = client.run("real_log", {"logged_dataset": dataset["slug"], "n_bootstrap": 100})
    assert response.status_code == 202 and slug
    assert client.get(f"/api/runs/{slug}").get_json()["run"]["result"]["labels"]["plumbing_test"] is False

    # Another account can neither see, use nor delete it.
    other.register(email="eve@example.com")
    assert all(d["is_demo"] for d in other.get("/api/datasets").get_json()["datasets"])
    stolen, _ = other.run("real_log", {"logged_dataset": dataset["slug"]})
    assert stolen.status_code == 422
    assert other.delete(f"/api/datasets/{dataset['slug']}").status_code == 404

    assert client.delete(f"/api/datasets/{dataset['slug']}").status_code == 200
    assert all(d["is_demo"] for d in client.get("/api/datasets").get_json()["datasets"])


def test_bad_uploads_explain_what_is_wrong(client):
    client.register()
    cases = [
        ({}, "Choose a CSV file"),
        (csv_upload(b"a,b\n1,2\n", "notes.txt"), "Upload a .csv file"),
        (csv_upload(b"a,b\n1,2\n"), "Required columns are missing"),
        (csv_upload(b""), "empty"),
    ]
    for data, fragment in cases:
        response = client.upload("/api/datasets", data)
        assert response.status_code == 422 and fragment in error(response)["fields"]["file"]


def test_built_in_logs_cannot_be_deleted(client):
    client.register()
    slug = next(iter(demo_slugs(client).values()))
    assert client.delete(f"/api/datasets/{slug}").status_code == 404


def test_template_and_demo_files_download(client):
    template = client.get("/api/datasets/template.csv")
    assert template.data.decode() == CONTRACT_TEMPLATE and "attachment" in template.headers["Content-Disposition"]
    demo = client.get("/api/datasets/demo/bts.csv")
    assert demo.data.decode().splitlines()[0].startswith(",timestamp,item_id,position,click,propensity_score")
    assert client.get("/api/datasets/demo/unknown.csv").status_code == 404


def test_upload_limit_per_account(tmp_path):
    from tests.conftest import ApiClient, make_app
    app = make_app(tmp_path, MAX_DATASETS_PER_USER=1)
    client = ApiClient(app)
    client.register()
    assert client.upload("/api/datasets", csv_upload(CONTRACT_TEMPLATE.encode())).status_code == 201
    second = client.upload("/api/datasets", csv_upload(CONTRACT_TEMPLATE.encode()))
    assert second.status_code == 409 and error(second)["code"] == "dataset_limit"


def test_oversized_uploads_are_refused_with_a_clear_message(tmp_path):
    from tests.conftest import ApiClient, make_app
    app = make_app(tmp_path, MAX_CONTENT_LENGTH=1024 * 1024)
    client = ApiClient(app)
    client.register()
    too_big = b"action,reward,pscore\n" + b"1,0,0.5\n" * 200_000          # about 1.6 MB
    response = client.upload("/api/datasets", csv_upload(too_big))
    assert response.status_code == 413
    assert error(response) == {"code": "file_too_large", "message": "The file is larger than the 1 MB limit."}
