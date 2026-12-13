"""Cross-cutting protections: API errors, CSRF, rate limits, response headers, identity helpers."""
from __future__ import annotations

import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from functools import wraps
from typing import Callable, Dict, Optional

from flask import current_app, g, jsonify, request, session

from .db import get_db

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class ApiError(Exception):
    """An error the API reports as JSON: ``{"error": {"code", "message", "fields"}}``."""

    def __init__(self, status: int, code: str, message: str, fields: Optional[Dict[str, str]] = None,
                 headers: Optional[dict] = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.fields = fields or {}
        self.headers = headers or {}

    def response(self):
        body = {"error": {"code": self.code, "message": self.message}}
        if self.fields:
            body["error"]["fields"] = self.fields
        response = jsonify(body)
        response.status_code = self.status
        for key, value in self.headers.items():
            response.headers[key] = value
        return response


def invalid(fields: Dict[str, str], message: str = "Some fields need attention.") -> ApiError:
    return ApiError(422, "validation_error", message, fields)


# ----------------------------------------------------------------------------- identity
def current_user():
    """The signed-in user as a row, or ``None``. Cached for the request."""
    if "user" not in g:
        g.user = None
        user_id = session.get("user_id")
        if user_id is not None:
            g.user = get_db().execute(
                "SELECT id, email, name, role, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
            if g.user is None:          # the account was deleted while the session lived on
                session.pop("user_id", None)
    return g.user


def visitor_token() -> str:
    """A random id that lets a visitor without an account own their runs in this browser."""
    token = session.get("visitor")
    if not token:
        token = secrets.token_urlsafe(18)
        session["visitor"] = token
        session.permanent = True
    return token


def owner_filter():
    """SQL fragment and parameters selecting rows owned by whoever is making the request."""
    user = current_user()
    if user is not None:
        return "user_id = ?", (user["id"],)
    return "user_id IS NULL AND owner_session = ?", (visitor_token(),)


def login_required(view: Callable):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if current_user() is None:
            raise ApiError(401, "sign_in_required", "Sign in to do this.")
        return view(*args, **kwargs)
    return wrapped


def admin_required(view: Callable):
    @wraps(view)
    def wrapped(*args, **kwargs):
        user = current_user()
        if user is None:
            raise ApiError(401, "sign_in_required", "Sign in to do this.")
        if user["role"] != "admin":
            raise ApiError(403, "forbidden", "This area is for the project team.")
        return view(*args, **kwargs)
    return wrapped


# ----------------------------------------------------------------------------- CSRF
def csrf_token() -> str:
    token = session.get("csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf"] = token
    return token


def check_csrf() -> None:
    """Every state-changing request must echo the session's token in a header (or form field)."""
    if request.method in SAFE_METHODS:
        return
    expected = session.get("csrf")
    supplied = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        raise ApiError(403, "csrf_failed", "This page is out of date. Reload it and try again.")


# ----------------------------------------------------------------------------- rate limits
class RateLimiter:
    """A sliding-window limiter held in memory, per process.

    Good enough to blunt password guessing and form spam on a single server.
    Behind several worker processes, put a shared limiter in front instead.
    """

    def __init__(self):
        self._hits: Dict[tuple, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, bucket: str, key: str, limit: int, window: float) -> Optional[int]:
        """Record a hit. Returns seconds to wait if the limit is exceeded, else ``None``."""
        now = time.monotonic()
        with self._lock:
            hits = self._hits[(bucket, key)]
            while hits and now - hits[0] > window:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, int(window - (now - hits[0])) + 1)
            hits.append(now)
            if len(self._hits) > 20000:      # stop the table growing without bound
                for stale in [k for k, v in self._hits.items() if not v or now - v[-1] > 3600]:
                    del self._hits[stale]
        return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()


def client_key() -> str:
    user_id = session.get("user_id")
    return f"user:{user_id}" if user_id else f"ip:{request.remote_addr or 'unknown'}"


def rate_limit(bucket: str, limit: int, window: float, key: Optional[Callable[[], str]] = None):
    """Decorator: allow ``limit`` calls per ``window`` seconds for each client."""
    def decorator(view: Callable):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if current_app.config.get("RATELIMIT_ENABLED", True):
                wait = limiter.hit(bucket, (key or client_key)(), limit, window)
                if wait is not None:
                    raise ApiError(429, "rate_limited",
                                   f"Too many attempts. Try again in {_wait_text(wait)}.",
                                   headers={"Retry-After": str(wait)})
            return view(*args, **kwargs)
        return wrapped
    return decorator


def _wait_text(seconds: int) -> str:
    if seconds < 90:
        return f"{seconds} seconds"
    return f"{round(seconds / 60)} minutes"


# ----------------------------------------------------------------------------- headers
CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self'",
    "img-src 'self' data:",
    "font-src 'self'",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
])


def apply_security_headers(response):
    response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response
