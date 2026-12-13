"""Server-rendered pages: content from the abstract, access rules, redirects and headers."""
import json
import re

import pytest
from markupsafe import escape

from causalguard import content
from causalguard.engine import params
from tests.conftest import ApiClient, make_app

PUBLIC_PAGES = ["/", "/approach", "/architecture", "/team", "/contact", "/api-reference", "/lab", "/benchmark",
                "/sensitivity", "/real-logs", "/runs", "/runs/anything", "/sign-in", "/create-account"]


@pytest.mark.parametrize("path", PUBLIC_PAGES)
def test_public_pages_render(client, path):
    response = client.get(path)
    assert response.status_code == 200
    html = response.data.decode()
    assert "<h1" in html or path == "/runs/anything"            # a run's heading is drawn once it loads
    assert 'name="csrf-token"' in html and "CausalGuard" in html
    assert "style=" not in html and "<style" not in html        # the content security policy forbids inline styles
    assert not re.search(r"<script(?![^>]*(src=|application/json))", html)   # and inline scripts


def test_pages_carry_the_abstracts_content(client):
    home = client.get("/").data.decode()
    assert "Did the policy actually work, or did it just look like it did?" in home
    assert "off by 0.126" in home and "off by 0.010" in home and "0.710" in home
    for person in content.TEAM:
        assert person["name"] not in home

    approach = client.get("/approach").data.decode()
    for heading in ("Problem and theme chosen", "Understanding of the challenge", "Proposed approach", "Minimum viable",
                    "Stretch ambitions", "Novelty and differentiation", "Evaluation plan", "Feasibility and risks"):
        assert heading in approach
    for effect in content.EFFECTS:
        assert effect["name"] in approach
    for focus in content.PROJECT["focus"]:
        assert focus in approach
    for risk in content.RISKS:
        assert str(escape(risk["risk"])) in approach

    architecture = client.get("/architecture").data.decode()
    for stage in content.PIPELINE:
        assert stage["title"] in architecture
    assert "architecture-from-abstract.png" in architecture

    team = client.get("/team").data.decode()
    for milestone in content.MILESTONES:
        assert milestone["what"] in team
    for person in content.TEAM:
        assert person["name"] not in team


def test_milestone_status_follows_the_calendar():
    from datetime import date
    assert [m["status"] for m in content.milestones(date(2026, 11, 1))] == ["current"] + ["upcoming"] * 4
    mid = content.milestones(date(2026, 11, 18))
    assert [m["status"] for m in mid] == ["done", "current", "upcoming", "upcoming", "upcoming"]
    assert mid[1]["days_left"] == 5
    assert [m["status"] for m in content.milestones(date(2026, 11, 27))][:3] == ["done", "done", "current"]
    assert all(m["status"] == "done" for m in content.milestones(date(2027, 1, 1)))


@pytest.mark.parametrize("path, kind", [("/lab", "simulation"), ("/benchmark", "benchmark"),
                                        ("/sensitivity", "sensitivity"), ("/real-logs", "real_log")])
def test_tool_pages_are_built_from_the_parameter_definitions(client, path, kind):
    html = client.get(path).data.decode()
    data = json.loads(re.search(r'<script type="application/json" id="page-data">(.*?)</script>', html, re.S).group(1))
    assert data["kind"] == kind and data["defaults"] == json.loads(json.dumps(params.defaults(kind)))
    assert [p["key"] for p in data["params"]] == [p.key for p in params.PARAM_SETS[kind]]
    for p in params.PARAM_SETS[kind]:
        assert f'name="{p.key}"' in html and str(escape(p.label)) in html
    for preset in params.PRESETS[kind]:
        assert preset["name"] in html


def test_account_pages_need_a_session_and_the_inbox_needs_the_team(tmp_path):
    app = make_app(tmp_path, ADMIN_EMAILS=["lead@example.com"])
    visitor, member, lead = ApiClient(app), ApiClient(app), ApiClient(app)
    assert visitor.get("/account").headers["Location"] == "/sign-in?next=/account"
    assert visitor.get("/team-inbox").headers["Location"] == "/sign-in?next=/team-inbox"

    member.register(email="member@example.com")
    assert member.get("/account").status_code == 200
    assert member.get("/team-inbox").status_code == 404
    assert "Inbox" not in member.get("/").data.decode()
    assert member.get("/sign-in").headers["Location"] == "/runs"     # already signed in

    lead.register(email="lead@example.com")
    assert lead.get("/team-inbox").status_code == 200
    assert "Inbox" in lead.get("/").data.decode()


@pytest.mark.parametrize("target, expected", [
    ("/account", "/account"),
    ("https://evil.example/steal", "/runs"),
    ("//evil.example", "/runs"),
    ("javascript:alert(1)", "/runs"),
])
def test_sign_in_only_redirects_within_the_site(client, target, expected):
    html = client.get("/sign-in", query_string={"next": target}).data.decode()
    data = json.loads(re.search(r'id="page-data">(.*?)</script>', html, re.S).group(1))
    assert data["next"] == expected


def test_unknown_pages_get_a_page_and_unknown_api_addresses_get_json(client):
    page = client.get("/no-such-page")
    assert page.status_code == 404 and "This page does not exist" in page.data.decode()
    api = client.get("/api/no-such-thing")
    assert api.status_code == 404 and api.is_json


def test_security_headers_and_static_files(client):
    response = client.get("/")
    policy = response.headers["Content-Security-Policy"]
    assert "script-src 'self'" in policy and "style-src 'self'" in policy and "object-src 'none'" in policy
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    for asset in ("css/tokens.css", "js/pages/tool.js", "js/charts/base.js", "fonts/bitter-variable.woff",
                  "fonts/OFL-Bitter.txt", "img/favicon.svg", "img/architecture-from-abstract.png"):
        assert client.get(f"/static/{asset}").status_code == 200


def test_user_supplied_text_is_escaped(client):
    client.register(name='<img src=x onerror="alert(1)">')
    html = client.get("/account").data.decode()
    assert "<img src=x" not in html and "&lt;img src=x" in html


def test_a_stalled_job_is_reported_as_failed_when_polled(tmp_path):
    from causalguard.db import connection
    app = make_app(tmp_path, JOB_STALE_SECONDS=60)
    client = ApiClient(app)
    # Queue nothing: plant a job that claims to be running but last reported long ago.
    client.get("/api/session")
    with client.http.session_transaction() as session:
        visitor = session["visitor"]
    with connection(app.config["DATABASE"]) as conn:
        conn.execute("INSERT INTO jobs (id, kind, title, config_json, status, owner_session, created_at, heartbeat_at) "
                     "VALUES ('stuck', 'simulation', 'Stuck', '{}', 'running', ?, '2020-01-01T00:00:00Z', "
                     "'2020-01-01T00:00:00Z')", (visitor,))
    job = client.get("/api/jobs/stuck").get_json()["job"]
    assert job["status"] == "failed" and "server stopped" in job["error"]


def test_home_page_says_why_the_lab_numbers_differ_from_the_pilot(client):
    home = client.get("/").get_data(as_text=True)
    assert "0.702" in home and "0.105" in home and "0.009" in home          # this site's own simulator, 200 seeds
    # The gap is the drift setting and the draw of seeds: at 0.76 this simulator's naive error is the pilot's.
    assert "the scenario's drift setting and the draw of seeds, not library versions" in home
    assert "At a drift of 0.76 instead of 0.6" in home and "0.127" in home


def test_approach_page_quotes_the_calibrated_thresholds(client):
    from causalguard.engine.diagnostics import RELATIVE_SE_IPW_CAUTION, RELATIVE_SE_UNRELIABLE

    page = client.get("/approach").get_data(as_text=True)
    assert f"caution when IPW's is above {RELATIVE_SE_IPW_CAUTION * 100:g}%" in page
    assert f"unreliable when SNIPW's and DR's is above {RELATIVE_SE_UNRELIABLE * 100:g}%" in page
    assert "square root of the number of logged rounds" in page


def test_tool_pages_carry_the_new_labels(client):
    assert "conservative bound" in client.get("/sensitivity").get_data(as_text=True)
    assert "format/plumbing test" in client.get("/real-logs").get_data(as_text=True)
