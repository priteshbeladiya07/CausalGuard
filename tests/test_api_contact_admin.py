"""The contact form and the team inbox."""
from tests.conftest import ApiClient, make_app

MESSAGE = {"name": "Grace Hopper", "email": "grace@example.com", "organization": "Navy", "topic": "question",
           "message": "How do you choose the clipping threshold for IPW?"}


def error(response):
    return response.get_json()["error"]


def test_contact_form_validates_each_field(client):
    response = client.post("/api/contact", {"name": "G", "email": "nope", "topic": "spam", "message": "too short"})
    assert response.status_code == 422
    assert set(error(response)["fields"]) == {"name", "email", "topic", "message"}


def test_messages_reach_the_inbox_and_only_the_team_can_read_them(tmp_path):
    app = make_app(tmp_path, ADMIN_EMAILS=["lead@example.com"])
    visitor, member, lead = ApiClient(app), ApiClient(app), ApiClient(app)
    assert visitor.post("/api/contact", MESSAGE).status_code == 201
    assert visitor.post("/api/contact", {**MESSAGE, "topic": "data", "name": "Second Sender"}).status_code == 201

    assert visitor.get("/api/admin/messages").status_code == 401
    member.register(email="member@example.com")
    assert member.get("/api/admin/messages").status_code == 403
    assert member.get("/api/admin/overview").status_code == 403

    lead.register(email="lead@example.com")
    inbox = lead.get("/api/admin/messages").get_json()
    assert inbox["total"] == 2 and inbox["messages"][0]["name"] == "Second Sender"
    assert inbox["messages"][1]["topic_label"] == "A question about the method"
    first_id = inbox["messages"][1]["id"]

    assert lead.patch(f"/api/admin/messages/{first_id}", {"status": "read"}).get_json()["message"]["status"] == "read"
    assert lead.patch(f"/api/admin/messages/{first_id}", {"status": "lost"}).status_code == 422
    assert lead.get("/api/admin/messages?status=new").get_json()["total"] == 1
    overview = lead.get("/api/admin/overview").get_json()
    assert overview["users"] == 2 and overview["messages"] == {"new": 1, "read": 1, "archived": 0}

    assert lead.delete(f"/api/admin/messages/{first_id}").status_code == 200
    assert lead.delete(f"/api/admin/messages/{first_id}").status_code == 404
    assert lead.get("/api/admin/messages").get_json()["total"] == 1


def test_scripts_that_fill_the_hidden_field_are_ignored_quietly(tmp_path):
    app = make_app(tmp_path, ADMIN_EMAILS=["lead@example.com"])
    bot, lead = ApiClient(app), ApiClient(app)
    assert bot.post("/api/contact", {**MESSAGE, "website": "http://spam.example"}).status_code == 201
    lead.register(email="lead@example.com")
    assert lead.get("/api/admin/messages").get_json()["total"] == 0


def test_contact_form_is_rate_limited(tmp_path):
    app = make_app(tmp_path, RATELIMIT_ENABLED=True)
    client = ApiClient(app)
    statuses = [client.post("/api/contact", MESSAGE).status_code for _ in range(6)]
    assert statuses == [201] * 5 + [429]


def test_unknown_api_addresses_answer_in_json(client):
    response = client.get("/api/nowhere")
    assert response.status_code == 404 and error(response)["code"] in {"http_error", "not_found"}
    assert client.get("/api/session").headers["Cache-Control"] == "no-store"
    assert "frame-ancestors 'none'" in client.get("/api/session").headers["Content-Security-Policy"]
