"""CausalGuard: off-policy evaluation and counterfactual verification, as a web application.

``create_app`` is the application factory. ``python run.py`` uses it for local
development; a WSGI server uses ``wsgi:app``.
"""
from __future__ import annotations

from typing import Optional

from flask import Flask

__version__ = "1.0.0"


def create_app(overrides: Optional[dict] = None) -> Flask:
    from . import cli, db, views
    from .api import api
    from .api.datasets import ensure_demo_datasets
    from .config import build_config
    from .jobs import JobRunner, fail_interrupted_jobs
    from .security import apply_security_headers

    config = build_config(overrides)
    app = Flask(__name__, instance_path=config["INSTANCE_DIR"])
    app.config.update(config)

    db.init_db(app.config["DATABASE"])
    fail_interrupted_jobs(app.config["DATABASE"])       # the queue is in-process: nothing survives a restart
    ensure_demo_datasets(app.config["DATABASE"], app.config["DATA_DIR"])

    app.extensions["causalguard_jobs"] = JobRunner(
        db_path=app.config["DATABASE"], data_dir=app.config["DATA_DIR"],
        workers=app.config["JOB_WORKERS"], inline=bool(app.config.get("JOBS_INLINE")))

    app.teardown_appcontext(db.close_db)
    app.after_request(apply_security_headers)
    app.register_blueprint(api)
    app.register_blueprint(views.pages)
    views.register_error_pages(app)
    cli.register(app)
    return app
