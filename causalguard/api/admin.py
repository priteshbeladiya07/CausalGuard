"""Team-only endpoints: the contact inbox and a usage overview."""
from __future__ import annotations

import math

from flask import jsonify, request

from ..db import get_db
from ..security import ApiError, admin_required, invalid
from . import api, json_body
from .contact import TOPICS

PER_PAGE = 20
STATUSES = ("new", "read", "archived")


def message_payload(row) -> dict:
    return {"id": row["id"], "name": row["name"], "email": row["email"], "organization": row["organization"],
            "topic": row["topic"], "topic_label": TOPICS.get(row["topic"], row["topic"]),
            "message": row["message"], "status": row["status"], "created_at": row["created_at"]}


@api.get("/admin/overview")
@admin_required
def admin_overview():
    db = get_db()
    runs = {row["kind"]: row["n"] for row in db.execute("SELECT kind, COUNT(*) AS n FROM runs GROUP BY kind")}
    messages = {row["status"]: row["n"] for row in
                db.execute("SELECT status, COUNT(*) AS n FROM contact_messages GROUP BY status")}
    return jsonify({
        "users": db.execute("SELECT COUNT(*) FROM users").fetchone()[0],
        "runs": {"total": sum(runs.values()), "by_kind": runs,
                 "shared": db.execute("SELECT COUNT(*) FROM runs WHERE is_public = 1").fetchone()[0]},
        "datasets": db.execute("SELECT COUNT(*) FROM datasets WHERE is_demo = 0").fetchone()[0],
        "messages": {status: messages.get(status, 0) for status in STATUSES},
        "jobs_active": db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')").fetchone()[0],
    })


@api.get("/admin/messages")
@admin_required
def admin_messages():
    status = request.args.get("status", "")
    where, values = "1 = 1", []
    if status in STATUSES:
        where, values = "status = ?", [status]
    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1
    db = get_db()
    total = db.execute(f"SELECT COUNT(*) FROM contact_messages WHERE {where}", values).fetchone()[0]
    pages = max(1, math.ceil(total / PER_PAGE))
    page = min(page, pages)
    rows = db.execute(f"SELECT * FROM contact_messages WHERE {where} ORDER BY created_at DESC, id DESC "
                      "LIMIT ? OFFSET ?", (*values, PER_PAGE, (page - 1) * PER_PAGE)).fetchall()
    return jsonify({"messages": [message_payload(r) for r in rows], "page": page, "pages": pages, "total": total})


def _message(message_id: int):
    row = get_db().execute("SELECT * FROM contact_messages WHERE id = ?", (message_id,)).fetchone()
    if row is None:
        raise ApiError(404, "not_found", "This message no longer exists.")
    return row


@api.patch("/admin/messages/<int:message_id>")
@admin_required
def admin_update_message(message_id: int):
    _message(message_id)
    status = json_body().get("status")
    if status not in STATUSES:
        raise invalid({"status": "Choose new, read or archived."})
    get_db().execute("UPDATE contact_messages SET status = ? WHERE id = ?", (status, message_id))
    return jsonify({"message": message_payload(_message(message_id))})


@api.delete("/admin/messages/<int:message_id>")
@admin_required
def admin_delete_message(message_id: int):
    _message(message_id)
    get_db().execute("DELETE FROM contact_messages WHERE id = ?", (message_id,))
    return jsonify({"ok": True})
