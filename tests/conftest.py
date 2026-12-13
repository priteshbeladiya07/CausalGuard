"""Shared fixtures: a fresh app and database per test, and a client that speaks the API's CSRF protocol."""
import pytest

from causalguard import create_app
from causalguard.security import limiter


def make_app(tmp_path, **overrides):
    config = {
        "INSTANCE_DIR": str(tmp_path / "instance"),
        "SECRET_KEY": "test-secret",
        "TESTING": True,
        "JOBS_INLINE": True,                          # run jobs inside the request so tests stay simple
        "RATELIMIT_ENABLED": False,
        "PASSWORD_HASH_METHOD": "pbkdf2:sha256:1000",  # fast hashing for tests only
    }
    config.update(overrides)
    return create_app(config)


class ApiClient:
    """Wraps Flask's test client: fetches the CSRF token once and sends it on every write."""

    def __init__(self, app):
        self.http = app.test_client()
        self._token = None

    @property
    def token(self):
        if self._token is None:
            self._token = self.http.get("/api/session").get_json()["csrf_token"]
        return self._token

    def _headers(self):
        return {"X-CSRF-Token": self.token}

    def get(self, path, **kwargs):
        return self.http.get(path, **kwargs)

    def post(self, path, json=None, **kwargs):
        response = self.http.post(path, json=json if json is not None else {}, headers=self._headers(), **kwargs)
        self._refresh(response)
        return response

    def patch(self, path, json=None):
        return self.http.patch(path, json=json or {}, headers=self._headers())

    def delete(self, path, json=None):
        response = self.http.delete(path, json=json or {}, headers=self._headers())
        self._refresh(response)
        return response

    def upload(self, path, data):
        return self.http.post(path, data=data, headers=self._headers(), content_type="multipart/form-data")

    def _refresh(self, response):
        # Signing in or out starts a new session, and with it a new token.
        body = response.get_json(silent=True) if response.is_json else None
        if isinstance(body, dict) and body.get("csrf_token"):
            self._token = body["csrf_token"]

    def register(self, email="ada@example.com", name="Ada Lovelace", password="correct horse battery"):
        return self.post("/api/auth/register", {"email": email, "name": name, "password": password})

    def login(self, email="ada@example.com", password="correct horse battery"):
        return self.post("/api/auth/login", {"email": email, "password": password})

    def run(self, kind="simulation", config=None, **extra):
        """Queue a run and return (response, saved-run slug or None)."""
        response = self.post("/api/runs", {"kind": kind, "config": config or {}, **extra})
        job = (response.get_json() or {}).get("job") or {}
        return response, job.get("run_slug")


@pytest.fixture
def app(tmp_path):
    limiter.reset()
    application = make_app(tmp_path)
    yield application
    application.extensions["causalguard_jobs"].shutdown()


@pytest.fixture
def client(app):
    return ApiClient(app)


@pytest.fixture
def other(app):
    """A second, independent browser."""
    return ApiClient(app)


SMALL_SIM = {"n_rounds": 1000, "n_bootstrap": 100}
