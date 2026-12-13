"""Pages. Each route renders a template; the interactive parts talk to the JSON API."""
from __future__ import annotations

from datetime import date
from urllib.parse import urlparse

from flask import Blueprint, abort, redirect, render_template, request, url_for

from . import __version__, content
from .engine import params
from .engine.diagnostics import RELATIVE_SE_IPW_CAUTION, RELATIVE_SE_UNRELIABLE
from .engine.estimators import ESTIMATOR_INFO, ESTIMATOR_ORDER, SHRINKAGE_GRID
from .jobs import STAGES
from .security import csrf_token, current_user

pages = Blueprint("pages", __name__)
TOOL_NAV = [("Lab", "pages.lab"), ("Benchmark", "pages.benchmark"), ("Sensitivity", "pages.sensitivity"),
            ("Real logs", "pages.real_logs")]

TOOLS = {
    "simulation": {
        "endpoint": "pages.lab", "name": "Simulation lab",
        "title": "Simulation lab",
        "lede": "Log data under one policy, estimate another, and score every estimate against the exact "
                "counterfactual.",
        "submit": "Run the scenario", "running": "Running the scenario",
    },
    "benchmark": {
        "endpoint": "pages.benchmark", "name": "Benchmark",
        "title": "Feedback-loop benchmark",
        "lede": "Many seeds through the closed loop, with every metric in the evaluation plan and a test of "
                "each claim.",
        "submit": "Run the benchmark", "running": "Running the benchmark",
    },
    "sensitivity": {
        "endpoint": "pages.sensitivity", "name": "Γ sensitivity",
        "title": "Hidden confounding and the Γ bound",
        "lede": "Plant a confounder the estimators cannot see, then ask how wrong the recorded propensities "
                "would have to be for the apparent improvement to disappear.",
        "submit": "Run the analysis", "running": "Running the analysis",
    },
    "real_log": {
        "endpoint": "pages.real_logs", "name": "Real logs",
        "title": "Real logs",
        "lede": "Estimate one policy's value from another policy's logs, then compare with the click rate "
                "that policy actually achieved.",
        "submit": "Evaluate the logs", "running": "Evaluating the logs",
    },
}


@pages.app_context_processor
def inject_globals():
    return {
        "project": content.PROJECT,
        "tool_nav": TOOL_NAV,
        "user": current_user(),
        "csrf_token": csrf_token(),
        "app_version": __version__,
        "current_year": date.today().year,
    }


def safe_next(target: str, fallback: str) -> str:
    """Only follow a redirect that stays on this site."""
    if target and target.startswith("/") and not target.startswith("//") and not urlparse(target).netloc:
        return target
    return fallback


# ----------------------------------------------------------------------------- project pages
@pages.get("/")
def home():
    return render_template("home.html", pilot=content.PILOT, lab=content.LAB, effects=content.EFFECTS,
                           novelty=content.NOVELTY,
                           pipeline=content.PIPELINE, milestones=content.milestones(),
                           worlds=content.WORLDS)


@pages.get("/approach")
def approach():
    return render_template("approach.html", c=content, shrinkage_grid=[g for g in SHRINKAGE_GRID if g < 1e9],
                           thresholds={"caution": RELATIVE_SE_IPW_CAUTION, "unreliable": RELATIVE_SE_UNRELIABLE})


@pages.get("/architecture")
def architecture():
    return render_template("architecture.html", pipeline=content.PIPELINE, stretch=content.PIPELINE_STRETCH)


@pages.get("/team")
def team():
    return render_template("team.html", milestones=content.milestones(),
                           risks=content.RISKS, today=date.today())


@pages.get("/contact")
def contact():
    return render_template("contact.html", topics=content.CONTACT_TOPICS)


@pages.get("/api-reference")
def api_reference():
    return render_template("api_reference.html")


# ----------------------------------------------------------------------------- tools
def _tool_page(kind: str):
    tool = TOOLS[kind]
    data = {
        "kind": kind,
        "defaults": params.defaults(kind),
        "presets": params.PRESETS[kind],
        "params": [p.to_dict() for p in params.PARAM_SETS[kind]],
        "stages": [{"key": key, "label": label} for key, label in STAGES[kind]],
        "estimators": [{"key": key, **ESTIMATOR_INFO[key]} for key in ESTIMATOR_ORDER],
        "labels": {"submit": tool["submit"], "running": tool["running"]},
    }
    return render_template(f"tools/{kind}.html", tool=tool, kind=kind, groups=params.groups(kind),
                           presets=params.PRESETS[kind], tool_data=data)


@pages.get("/lab")
def lab():
    return _tool_page("simulation")


@pages.get("/benchmark")
def benchmark():
    return _tool_page("benchmark")


@pages.get("/sensitivity")
def sensitivity():
    return _tool_page("sensitivity")


@pages.get("/real-logs")
def real_logs():
    return _tool_page("real_log")


@pages.get("/runs")
def runs():
    return render_template("runs.html")


@pages.get("/runs/<slug>")
def run_detail(slug: str):
    return render_template("run.html", slug=slug, tools={k: url_for(v["endpoint"]) for k, v in TOOLS.items()})


# ----------------------------------------------------------------------------- accounts
@pages.get("/sign-in")
def sign_in():
    target = safe_next(request.args.get("next", ""), url_for("pages.runs"))
    if current_user() is not None:
        return redirect(target)
    return render_template("auth.html", mode="sign-in", next=target)


@pages.get("/create-account")
def create_account():
    target = safe_next(request.args.get("next", ""), url_for("pages.runs"))
    if current_user() is not None:
        return redirect(target)
    return render_template("auth.html", mode="create-account", next=target)


@pages.get("/account")
def account():
    if current_user() is None:
        return redirect(url_for("pages.sign_in", next=url_for("pages.account")))
    return render_template("account.html")


@pages.get("/team-inbox")
def team_inbox():
    user = current_user()
    if user is None:
        return redirect(url_for("pages.sign_in", next=url_for("pages.team_inbox")))
    if user["role"] != "admin":
        abort(404)
    return render_template("inbox.html")


# ----------------------------------------------------------------------------- errors
def register_error_pages(app) -> None:
    def wants_json() -> bool:
        return request.path.startswith("/api/")

    @app.errorhandler(404)
    def not_found(_error):
        if wants_json():
            return {"error": {"code": "not_found", "message": "Nothing lives at this address."}}, 404
        return render_template("error.html", code=404, title="This page does not exist",
                               text="The address may be mistyped, or the page may have moved."), 404

    @app.errorhandler(500)
    def server_error(_error):
        if wants_json():
            return {"error": {"code": "server_error", "message": "Something went wrong on the server."}}, 500
        return render_template("error.html", code=500, title="Something went wrong on our side",
                               text="The error has been logged. Try again in a moment."), 500
