"""Uploaded logs for the real-log track."""
from __future__ import annotations

import json
import secrets
from functools import lru_cache
from pathlib import Path

from flask import Response, current_app, jsonify, request
from werkzeug.utils import secure_filename

from ..db import connection, dumps, get_db, utcnow
from ..engine.pipeline import ContractError
from ..engine.real_logs import CONTRACT_TEMPLATE, demo_csv_bytes, generate_demo_logs, parse_log_csv
from ..security import ApiError, current_user, invalid, login_required, rate_limit
from . import api
from .accounts import text

# The built-in logs are synthetic files in the Open Bandit column layout. Running on them is a
# format/plumbing test: it shows the layout loads and flows through the pipeline, nothing more.
PLUMBING_TEST_LABEL = "Format/plumbing test"
DEMO_SETS = {
    "bts": {"name": f"{PLUMBING_TEST_LABEL}: bts-like policy (synthetic)", "policy": "bts-like", "campaign": "demo"},
    "random": {"name": f"{PLUMBING_TEST_LABEL}: random policy (synthetic)", "policy": "random", "campaign": "demo"},
}


def dataset_payload(row, user=None) -> dict:
    return {
        "slug": row["slug"], "name": row["name"], "campaign": row["campaign"], "policy": row["policy"],
        "is_demo": bool(row["is_demo"]), "original_filename": row["original_filename"],
        "stats": json.loads(row["stats_json"]), "size_bytes": row["size_bytes"], "created_at": row["created_at"],
        "owned": bool(user is not None and row["user_id"] == user["id"]),
    }


def store_parsed(conn, data_dir: str, parsed, *, name: str, user_id, original_filename: str = "",
                 campaign: str = "", policy: str = "", is_demo: bool = False):
    slug = secrets.token_urlsafe(8)
    storage_name = f"{slug}.npz"
    path = Path(data_dir) / storage_name
    parsed.save(path)
    conn.execute(
        """INSERT INTO datasets (slug, user_id, name, original_filename, campaign, policy, is_demo,
                                 storage_name, stats_json, size_bytes, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (slug, user_id, name, original_filename, campaign, policy, 1 if is_demo else 0, storage_name,
         dumps(parsed.stats()), path.stat().st_size, utcnow()))
    return slug


@lru_cache(maxsize=1)
def _demo_frames():
    return generate_demo_logs()


@lru_cache(maxsize=1)
def _demo_parsed():
    import io
    return {key: parse_log_csv(io.BytesIO(demo_csv_bytes(frame))) for key, frame in _demo_frames().items()}


def ensure_demo_datasets(db_path: str, data_dir: str) -> None:
    """Create the two built-in format/plumbing-test logs (synthetic) the first time the app starts."""
    with connection(db_path) as conn:
        existing = {row["policy"] for row in conn.execute("SELECT policy FROM datasets WHERE is_demo = 1")}
        for key, meta in DEMO_SETS.items():
            if meta["policy"] in existing:
                # A database made before the logs were renamed keeps its files and takes the new name.
                conn.execute("UPDATE datasets SET name = ? WHERE is_demo = 1 AND policy = ? AND name != ?",
                             (meta["name"], meta["policy"], meta["name"]))
                continue
            store_parsed(conn, data_dir, _demo_parsed()[key], name=meta["name"], user_id=None,
                         original_filename=f"format_plumbing_test_{key}_obd_layout.csv", campaign=meta["campaign"],
                         policy=meta["policy"], is_demo=True)


def remove_dataset_files(db, user_id: int) -> None:
    for row in db.execute("SELECT storage_name FROM datasets WHERE user_id = ?", (user_id,)).fetchall():
        _unlink(row["storage_name"])


def _unlink(storage_name: str) -> None:
    path = Path(current_app.config["DATA_DIR"]) / storage_name
    try:
        path.unlink()
    except FileNotFoundError:
        pass


@api.get("/datasets")
def list_datasets():
    user = current_user()
    db = get_db()
    if user is not None:
        rows = db.execute("SELECT * FROM datasets WHERE is_demo = 1 OR user_id = ? "
                          "ORDER BY is_demo DESC, created_at DESC", (user["id"],)).fetchall()
    else:
        rows = db.execute("SELECT * FROM datasets WHERE is_demo = 1 ORDER BY id").fetchall()
    return jsonify({"datasets": [dataset_payload(r, user) for r in rows], "signed_in": user is not None,
                    "max_upload_mb": current_app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)})


@api.post("/datasets")
@login_required
@rate_limit("upload", 30, 3600)
def upload_dataset():
    user = current_user()
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        raise invalid({"file": "Choose a CSV file to upload."})
    filename = secure_filename(upload.filename) or "log.csv"
    if not filename.lower().endswith(".csv"):
        raise invalid({"file": "Upload a .csv file."})
    db = get_db()
    count = db.execute("SELECT COUNT(*) FROM datasets WHERE user_id = ?", (user["id"],)).fetchone()[0]
    limit = current_app.config["MAX_DATASETS_PER_USER"]
    if count >= limit:
        raise ApiError(409, "dataset_limit", f"You have {limit} logs stored, which is the limit. "
                                             "Delete one to upload another.")
    try:
        parsed = parse_log_csv(upload.stream)
    except ContractError as exc:
        raise invalid({"file": str(exc)}, "This file does not meet the logged-data contract.")
    name = text(request.form.get("name"), 80) or filename.rsplit(".", 1)[0][:80]
    slug = store_parsed(db, current_app.config["DATA_DIR"], parsed, name=name, user_id=user["id"],
                        original_filename=filename, campaign=text(request.form.get("campaign"), 40),
                        policy=text(request.form.get("policy"), 40))
    row = db.execute("SELECT * FROM datasets WHERE slug = ?", (slug,)).fetchone()
    return jsonify({"dataset": dataset_payload(row, user)}), 201


@api.delete("/datasets/<slug>")
@login_required
def delete_dataset(slug: str):
    user = current_user()
    db = get_db()
    row = db.execute("SELECT * FROM datasets WHERE slug = ? AND user_id = ? AND is_demo = 0",
                     (slug, user["id"])).fetchone()
    if row is None:
        raise ApiError(404, "not_found", "This log does not exist or is not yours to delete.")
    db.execute("DELETE FROM datasets WHERE id = ?", (row["id"],))
    _unlink(row["storage_name"])
    return jsonify({"ok": True})


@api.get("/datasets/template.csv")
def dataset_template():
    response = Response(CONTRACT_TEMPLATE, mimetype="text/csv")
    response.headers["Content-Disposition"] = 'attachment; filename="causalguard-contract-template.csv"'
    return response


@api.get("/datasets/demo/<name>.csv")
def demo_csv(name: str):
    if name not in DEMO_SETS:
        raise ApiError(404, "not_found", "There is no built-in log with this name.")
    response = Response(demo_csv_bytes(_demo_frames()[name]), mimetype="text/csv")
    response.headers["Content-Disposition"] = f'attachment; filename="format_plumbing_test_{name}_obd_layout.csv"'
    return response
