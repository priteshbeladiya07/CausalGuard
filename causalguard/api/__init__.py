"""The JSON API. Every route lives under ``/api`` and answers in JSON.

Errors always have the same shape::

    {"error": {"code": "validation_error", "message": "...", "fields": {"email": "..."}}}
"""
from __future__ import annotations

from flask import Blueprint, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from ..security import ApiError, check_csrf

api = Blueprint("api", __name__, url_prefix="/api")


def json_body() -> dict:
    """The request body as a JSON object, or a 400 the client can show."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError(400, "bad_request", "Send a JSON object in the request body.")
    return data


@api.before_request
def _protect():
    check_csrf()


@api.errorhandler(ApiError)
def _api_error(error: ApiError):
    return error.response()


@api.errorhandler(RequestEntityTooLarge)
def _too_large(_error):
    from flask import current_app
    limit = current_app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return ApiError(413, "file_too_large", f"The file is larger than the {limit} MB limit.").response()


@api.errorhandler(HTTPException)
def _http_error(error: HTTPException):
    messages = {404: "Nothing lives at this address.", 405: "This address does not accept that method."}
    return ApiError(error.code or 500, "http_error", messages.get(error.code, error.description)).response()


@api.errorhandler(Exception)
def _unexpected(error: Exception):
    from flask import current_app
    current_app.logger.exception("Unhandled API error: %s", error)
    return ApiError(500, "server_error", "Something went wrong on the server. Try again.").response()


from . import accounts, admin, contact, datasets, runs  # noqa: E402,F401  (register routes)
