"""Accounts: register, sign in, sign out, profile, password, deletion."""
from __future__ import annotations

import re

from flask import current_app, jsonify, session
from werkzeug.security import check_password_hash, generate_password_hash

from ..db import get_db, utcnow
from ..security import (ApiError, csrf_token, current_user, invalid, login_required, rate_limit, visitor_token)
from . import api, json_body

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]{2,}$")
MIN_PASSWORD = 10
MAX_PASSWORD = 200
# Checked when the email is unknown, so a wrong email and a wrong password take the same time.
_DUMMY_HASH = generate_password_hash("not-a-real-password", method="pbkdf2:sha256:1000")


def text(value, limit: int) -> str:
    """Trim, drop control characters and cap the length of a submitted string."""
    if not isinstance(value, str):
        return ""
    cleaned = "".join(ch for ch in value if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    return cleaned.strip()[:limit]


def validate_email(value) -> str:
    email = text(value, 254).lower()
    return email if EMAIL_RE.match(email) else ""


def password_problem(password, email: str = "") -> str:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters."
    if len(password) > MAX_PASSWORD:
        return f"Use at most {MAX_PASSWORD} characters."
    if email and password.lower() == email.lower():
        return "Choose a password that is not your email address."
    return ""


def user_payload(user) -> dict:
    return {"id": user["id"], "email": user["email"], "name": user["name"], "role": user["role"],
            "created_at": user["created_at"]}


def _start_session(user_id: int) -> int:
    """Sign the user in and hand over any runs made in this browser before they had an account."""
    visitor = session.get("visitor")
    session.clear()                      # a fresh session id for the signed-in user
    session["user_id"] = user_id
    session.permanent = True
    csrf_token()
    claimed = 0
    if visitor:
        db = get_db()
        claimed = db.execute("UPDATE runs SET user_id = ?, owner_session = NULL "
                             "WHERE user_id IS NULL AND owner_session = ?", (user_id, visitor)).rowcount
        db.execute("UPDATE jobs SET user_id = ?, owner_session = NULL "
                   "WHERE user_id IS NULL AND owner_session = ?", (user_id, visitor))
    return claimed


@api.get("/session")
def session_info():
    user = current_user()
    db = get_db()
    if user is not None:
        runs = db.execute("SELECT COUNT(*) FROM runs WHERE user_id = ?", (user["id"],)).fetchone()[0]
    else:
        runs = db.execute("SELECT COUNT(*) FROM runs WHERE user_id IS NULL AND owner_session = ?",
                          (visitor_token(),)).fetchone()[0]
    return jsonify({"user": user_payload(user) if user else None, "csrf_token": csrf_token(), "runs": runs})


@api.post("/auth/register")
@rate_limit("register", 8, 3600)
def register():
    data = json_body()
    name = text(data.get("name"), 80)
    email = validate_email(data.get("email"))
    password = data.get("password")
    errors = {}
    if len(name) < 2:
        errors["name"] = "Enter your name."
    if not email:
        errors["email"] = "Enter an email address like name@example.com."
    problem = password_problem(password, email)
    if problem:
        errors["password"] = problem
    if errors:
        raise invalid(errors)

    db = get_db()
    if db.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
        raise invalid({"email": "An account with this email already exists. Sign in instead."})
    role = "admin" if email in current_app.config["ADMIN_EMAILS"] else "member"
    now = utcnow()
    cursor = db.execute(
        "INSERT INTO users (email, name, password_hash, role, created_at, last_login_at) VALUES (?, ?, ?, ?, ?, ?)",
        (email, name, generate_password_hash(password, method=current_app.config["PASSWORD_HASH_METHOD"]),
         role, now, now))
    claimed = _start_session(cursor.lastrowid)
    user = db.execute("SELECT id, email, name, role, created_at FROM users WHERE id = ?",
                      (cursor.lastrowid,)).fetchone()
    return jsonify({"user": user_payload(user), "claimed_runs": claimed, "csrf_token": csrf_token()}), 201


@api.post("/auth/login")
@rate_limit("login", 10, 300)
def login():
    data = json_body()
    email = validate_email(data.get("email"))
    password = data.get("password") if isinstance(data.get("password"), str) else ""
    errors = {}
    if not email:
        errors["email"] = "Enter the email address you registered with."
    if not password:
        errors["password"] = "Enter your password."
    if errors:
        raise invalid(errors)

    db = get_db()
    row = db.execute("SELECT id, password_hash FROM users WHERE email = ?", (email,)).fetchone()
    valid = check_password_hash(row["password_hash"] if row else _DUMMY_HASH, password)
    if row is None or not valid:
        raise ApiError(401, "invalid_credentials", "Email or password is incorrect.")
    db.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (utcnow(), row["id"]))
    claimed = _start_session(row["id"])
    user = db.execute("SELECT id, email, name, role, created_at FROM users WHERE id = ?", (row["id"],)).fetchone()
    return jsonify({"user": user_payload(user), "claimed_runs": claimed, "csrf_token": csrf_token()})


@api.post("/auth/logout")
def logout():
    session.clear()
    return jsonify({"ok": True, "csrf_token": csrf_token()})


@api.patch("/account")
@login_required
def update_account():
    name = text(json_body().get("name"), 80)
    if len(name) < 2:
        raise invalid({"name": "Enter your name."})
    db = get_db()
    db.execute("UPDATE users SET name = ? WHERE id = ?", (name, current_user()["id"]))
    user = db.execute("SELECT id, email, name, role, created_at FROM users WHERE id = ?",
                      (current_user()["id"],)).fetchone()
    return jsonify({"user": user_payload(user)})


@api.post("/account/password")
@login_required
@rate_limit("password", 8, 900)
def change_password():
    data = json_body()
    user = current_user()
    db = get_db()
    stored = db.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()["password_hash"]
    current = data.get("current_password") if isinstance(data.get("current_password"), str) else ""
    if not check_password_hash(stored, current):
        raise invalid({"current_password": "That is not your current password."})
    problem = password_problem(data.get("new_password"), user["email"])
    if problem:
        raise invalid({"new_password": problem})
    if data["new_password"] == current:
        raise invalid({"new_password": "Choose a password you have not just used."})
    db.execute("UPDATE users SET password_hash = ? WHERE id = ?",
               (generate_password_hash(data["new_password"], method=current_app.config["PASSWORD_HASH_METHOD"]),
                user["id"]))
    return jsonify({"ok": True})


@api.delete("/account")
@login_required
@rate_limit("delete-account", 5, 900)
def delete_account():
    from .datasets import remove_dataset_files
    data = json_body()
    user = current_user()
    db = get_db()
    stored = db.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()["password_hash"]
    password = data.get("password") if isinstance(data.get("password"), str) else ""
    if not check_password_hash(stored, password):
        raise invalid({"password": "That is not your password."})
    remove_dataset_files(db, user["id"])
    db.execute("DELETE FROM users WHERE id = ?", (user["id"],))   # runs, jobs and datasets cascade
    session.clear()
    return jsonify({"ok": True, "csrf_token": csrf_token()})
