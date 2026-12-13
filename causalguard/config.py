"""Configuration. Everything can be overridden with environment variables or a ``.env`` file."""
from __future__ import annotations

import os
import secrets
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from a .env file without overriding the real environment."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _flag(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _secret_key(instance_dir: Path) -> str:
    """Use the configured key, or create one once and keep it so sessions survive restarts."""
    configured = os.environ.get("CAUSALGUARD_SECRET_KEY")
    if configured:
        return configured
    key_file = instance_dir / "secret_key"
    if key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip()
    key = secrets.token_hex(32)
    key_file.write_text(key, encoding="utf-8")
    try:
        key_file.chmod(0o600)
    except OSError:  # pragma: no cover - not every filesystem supports it
        pass
    return key


def build_config(overrides: dict | None = None) -> dict:
    load_dotenv(PROJECT_ROOT / ".env")
    overrides = overrides or {}
    instance_dir = Path(overrides.get("INSTANCE_DIR") or os.environ.get("CAUSALGUARD_INSTANCE_DIR")
                        or PROJECT_ROOT / "instance")
    instance_dir.mkdir(parents=True, exist_ok=True)
    data_dir = instance_dir / "datasets"
    data_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "INSTANCE_DIR": str(instance_dir),
        "DATABASE": str(instance_dir / "causalguard.sqlite3"),
        "DATA_DIR": str(data_dir),
        "SECRET_KEY": overrides.get("SECRET_KEY") or _secret_key(instance_dir),
        # Cookies
        "SESSION_COOKIE_NAME": "causalguard_session",
        "SESSION_COOKIE_HTTPONLY": True,
        "SESSION_COOKIE_SAMESITE": "Lax",
        "SESSION_COOKIE_SECURE": _flag("CAUSALGUARD_SECURE_COOKIES"),
        "PERMANENT_SESSION_LIFETIME": timedelta(days=14),
        # Uploads
        "MAX_CONTENT_LENGTH": int(os.environ.get("CAUSALGUARD_MAX_UPLOAD_MB", "48")) * 1024 * 1024,
        "MAX_DATASETS_PER_USER": 20,
        # Accounts
        "PASSWORD_HASH_METHOD": "pbkdf2:sha256:600000",
        "ADMIN_EMAILS": [e.strip().lower() for e in os.environ.get("CAUSALGUARD_ADMIN_EMAILS", "").split(",")
                         if e.strip()],
        # Background jobs
        "JOB_WORKERS": int(os.environ.get("CAUSALGUARD_JOB_WORKERS", "2")),
        "MAX_ACTIVE_JOBS_PER_OWNER": 2,
        "MAX_QUEUED_JOBS": 24,
        "JOB_STALE_SECONDS": 180,
        "ANONYMOUS_RUN_RETENTION_DAYS": 30,
        # Abuse limits
        "RATELIMIT_ENABLED": True,
        "JSON_SORT_KEYS": False,
        "TESTING": False,
    }
    config.update(overrides)
    return config
