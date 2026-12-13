"""Browser tests. They start the real app on a local port and drive it with headless Chromium.

Skipped automatically when Playwright or its browser is not installed:

    pip install playwright && playwright install chromium
"""
import logging
import threading

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    from werkzeug.serving import make_server

    from causalguard import create_app
    from causalguard.security import limiter

    limiter.reset()
    logging.getLogger("werkzeug").setLevel(logging.ERROR)        # keep the request log out of test output
    app = create_app({
        "INSTANCE_DIR": str(tmp_path_factory.mktemp("instance")),
        "SECRET_KEY": "browser-test-secret",
        "PASSWORD_HASH_METHOD": "pbkdf2:sha256:1000",
        "ADMIN_EMAILS": ["lead@example.com"],
        "RATELIMIT_ENABLED": False,
    })
    httpd = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    app.extensions["causalguard_jobs"].shutdown()


@pytest.fixture(scope="session")
def browser():
    with playwright_sync.sync_playwright() as p:
        try:
            chromium = p.chromium.launch()
        except Exception as exc:  # the browser binary is missing
            pytest.skip(f"Chromium is not available to Playwright: {exc}")
        yield chromium
        chromium.close()


class Session:
    """One browser profile. Collects script errors so a test fails if the page threw."""

    def __init__(self, browser, base, width=1280, height=900):
        self.base = base
        self.context = browser.new_context(viewport={"width": width, "height": height}, base_url=base)
        self.context.set_default_timeout(20000)
        self.page = self.context.new_page()
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("console", self._console)

    def _console(self, message):
        # A 4xx from a deliberately invalid request is expected; anything else red is not.
        if message.type == "error" and "Failed to load resource" not in message.text:
            self.errors.append(message.text)

    def open(self, path):
        self.page.goto(path, wait_until="networkidle")
        return self.page

    def close(self):
        self.context.close()


@pytest.fixture
def visit(browser, server):
    sessions = []

    def start(width=1280, height=900):
        session = Session(browser, server, width, height)
        sessions.append(session)
        return session

    yield start
    problems = [error for session in sessions for error in session.errors]
    for session in sessions:
        session.close()
    assert not problems, f"The page reported script errors: {problems}"
