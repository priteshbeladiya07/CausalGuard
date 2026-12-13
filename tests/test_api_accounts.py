"""Accounts, sessions and the protections around them."""
from tests.conftest import ApiClient, make_app


def error(response):
    return response.get_json()["error"]


def test_a_new_visitor_has_a_csrf_token_and_no_user(client):
    body = client.get("/api/session").get_json()
    assert body["user"] is None and len(body["csrf_token"]) > 20 and body["runs"] == 0


def test_writes_without_the_csrf_token_are_refused(client):
    response = client.http.post("/api/auth/register", json={"email": "a@b.co", "name": "A B", "password": "x" * 12})
    assert response.status_code == 403 and error(response)["code"] == "csrf_failed"
    wrong = client.http.post("/api/contact", json={}, headers={"X-CSRF-Token": "nope"})
    assert wrong.status_code == 403


def test_registration_reports_every_invalid_field(client):
    response = client.post("/api/auth/register", {"email": "not-an-email", "name": " ", "password": "short"})
    assert response.status_code == 422
    fields = error(response)["fields"]
    assert set(fields) == {"name", "email", "password"}
    assert fields["password"] == "Use at least 10 characters."


def test_password_cannot_be_the_email_address(client):
    response = client.post("/api/auth/register", {"email": "ada@example.com", "name": "Ada",
                                                  "password": "ada@example.com"})
    assert "password" in error(response)["fields"]


def test_registering_signs_the_user_in(client):
    response = client.register()
    assert response.status_code == 201
    assert response.get_json()["user"]["email"] == "ada@example.com"
    session = client.get("/api/session").get_json()
    assert session["user"]["name"] == "Ada Lovelace" and session["user"]["role"] == "member"


def test_email_addresses_are_unique_whatever_their_case(client, other):
    client.register()
    response = other.register(email="ADA@example.com")
    assert response.status_code == 422 and "already exists" in error(response)["fields"]["email"]


def test_sign_in_rejects_a_wrong_password_without_saying_which_part_was_wrong(client, other):
    client.register()
    for email, password in (("ada@example.com", "wrong password here"), ("nobody@example.com", "whatever else")):
        response = other.login(email, password)
        assert response.status_code == 401 and error(response)["message"] == "Email or password is incorrect."
    assert other.get("/api/session").get_json()["user"] is None


def test_sign_in_and_sign_out(client, other):
    client.register()
    assert other.login().status_code == 200
    assert other.get("/api/session").get_json()["user"]["email"] == "ada@example.com"
    assert other.post("/api/auth/logout").status_code == 200
    assert other.get("/api/session").get_json()["user"] is None


def test_profile_and_password_can_be_changed(client, other):
    client.register()
    assert client.patch("/api/account", {"name": "Ada King"}).get_json()["user"]["name"] == "Ada King"
    assert client.patch("/api/account", {"name": ""}).status_code == 422

    wrong = client.post("/api/account/password", {"current_password": "nope", "new_password": "a new passphrase"})
    assert "current_password" in error(wrong)["fields"]
    weak = client.post("/api/account/password", {"current_password": "correct horse battery", "new_password": "tiny"})
    assert "new_password" in error(weak)["fields"]
    assert client.post("/api/account/password", {"current_password": "correct horse battery",
                                                 "new_password": "a new passphrase"}).status_code == 200
    assert other.login(password="correct horse battery").status_code == 401
    assert other.login(password="a new passphrase").status_code == 200


def test_account_endpoints_need_a_signed_in_user(client):
    assert client.patch("/api/account", {"name": "X Y"}).status_code == 401
    assert client.delete("/api/account", {"password": "x"}).status_code == 401


def test_deleting_an_account_removes_its_runs(client, other):
    client.register()
    _, slug = client.run(config={"n_rounds": 1000, "n_bootstrap": 100})
    assert client.patch(f"/api/runs/{slug}", {"is_public": True}).status_code == 200
    assert other.get(f"/api/runs/{slug}").status_code == 200

    assert client.delete("/api/account", {"password": "wrong"}).status_code == 422
    assert client.delete("/api/account", {"password": "correct horse battery"}).status_code == 200
    assert client.get("/api/session").get_json()["user"] is None
    assert other.get(f"/api/runs/{slug}").status_code == 404
    assert other.login().status_code == 401


def test_the_first_configured_team_email_becomes_an_admin(tmp_path):
    app = make_app(tmp_path, ADMIN_EMAILS=["lead@example.com"])
    lead, member = ApiClient(app), ApiClient(app)
    assert lead.register(email="lead@example.com").get_json()["user"]["role"] == "admin"
    assert member.register(email="member@example.com").get_json()["user"]["role"] == "member"


def test_repeated_sign_in_attempts_are_rate_limited(tmp_path):
    app = make_app(tmp_path, RATELIMIT_ENABLED=True)
    client = ApiClient(app)
    statuses = [client.login("ada@example.com", "guess number %d" % i).status_code for i in range(12)]
    assert statuses[:10] == [401] * 10 and statuses[10:] == [429, 429]
    limited = client.login("ada@example.com", "one more guess")
    assert int(limited.headers["Retry-After"]) > 0 and "Too many attempts" in error(limited)["message"]
