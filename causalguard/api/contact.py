"""The contact form."""
from __future__ import annotations

from flask import jsonify

from ..db import get_db, utcnow
from ..security import current_user, invalid, rate_limit
from . import api, json_body
from .accounts import text, validate_email

TOPICS = {
    "question": "A question about the method",
    "reproduce": "Reproducing a result",
    "data": "Using my own logged data",
    "collaborate": "Working with the team",
    "other": "Something else",
}


@api.post("/contact")
@rate_limit("contact", 5, 3600)
def send_message():
    data = json_body()
    # A field people never see. Scripts that fill every input reveal themselves here.
    if text(data.get("website"), 200):
        return jsonify({"ok": True}), 201
    name = text(data.get("name"), 80)
    email = validate_email(data.get("email"))
    organization = text(data.get("organization"), 120)
    topic = data.get("topic")
    message = text(data.get("message"), 4000)
    errors = {}
    if len(name) < 2:
        errors["name"] = "Enter your name."
    if not email:
        errors["email"] = "Enter an email address we can reply to."
    if topic not in TOPICS:
        errors["topic"] = "Choose what your message is about."
    if len(message) < 20:
        errors["message"] = "Write at least 20 characters so we can help."
    if errors:
        raise invalid(errors)
    user = current_user()
    get_db().execute(
        "INSERT INTO contact_messages (name, email, organization, topic, message, user_id, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (name, email, organization, topic, message, user["id"] if user else None, utcnow()))
    return jsonify({"ok": True}), 201
