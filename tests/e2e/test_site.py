"""End-to-end flows in a real browser: the pages, the four tools, accounts, sharing, uploads, the inbox."""
import re

import pytest

from causalguard.engine.real_logs import demo_csv_bytes, generate_demo_logs

PASSWORD = "correct horse battery"


def register(page, email, name="Ada Lovelace"):
    page.goto("/create-account", wait_until="networkidle")
    page.fill("#f-name", name)
    page.fill("#f-email", email)
    page.fill("#f-password", PASSWORD)
    page.click("#auth-form button[type=submit]")
    page.wait_for_url("**/runs")


def run_tool(page, timeout=90000):
    page.click("#run-button")
    page.wait_for_selector("#results-report .verdict__headline", timeout=timeout)
    page.wait_for_selector("#results-report:not(.is-loading)")


def shown(page, selector):
    """Text of an element once it is no longer hidden (errors arrive after the server answers)."""
    page.wait_for_selector(f"{selector}:not([hidden])")
    return page.inner_text(selector)


def overflow(page):
    return page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")


# ----------------------------------------------------------------------------- project pages
@pytest.mark.parametrize("path, heading", [
    ("/", "Did the policy actually work, or did it just look like it did?"),
    ("/approach", "The approach"),
    ("/architecture", "System architecture"),
    ("/team", "Team and milestones"),
    ("/contact", "Contact the team"),
    ("/api-reference", "API reference"),
    ("/runs", "Saved runs"),
    ("/sign-in", "Sign in"),
])
@pytest.mark.parametrize("width", [1280, 820, 390])
def test_pages_render_without_sideways_scrolling(visit, path, heading, width):
    page = visit(width, 900).open(path)
    assert page.inner_text("h1").strip() == heading
    assert overflow(page) == 0
    assert page.locator("footer.site-footer").is_visible()


def test_home_live_check_reruns_and_links_into_the_lab(visit):
    page = visit().open("/")
    page.wait_for_selector("#live-verdict:not([hidden])")
    assert page.locator("#live-chart svg").count() == 1
    first_seed = page.inner_text("#live-meta")
    assert first_seed.startswith("Seed ")
    page.click("#live-rerun")
    page.wait_for_function("seed => document.getElementById('live-meta').textContent !== seed", arg=first_seed)
    seed = re.search(r"Seed (\d+)", page.inner_text("#live-meta")).group(1)
    page.click("#live-open")
    page.wait_for_url("**/lab?preset=drift-trap&seed=*")
    page.wait_for_load_state("networkidle")
    assert page.input_value("#f-seed") == seed


def test_navigation_menu_opens_on_a_phone(visit):
    page = visit(390, 844).open("/")
    assert not page.locator("#site-nav").is_visible()
    page.click("[data-nav-toggle]")
    assert page.locator("#site-nav").is_visible()
    page.click("#site-nav >> text=Benchmark")
    page.wait_for_url("**/benchmark")
    assert page.inner_text("h1").strip() == "Feedback-loop benchmark"


def test_unknown_address_shows_a_helpful_page(visit):
    page = visit().open("/no-such-page")
    assert "This page does not exist" in page.inner_text("h1")
    assert page.locator("text=Go to the home page").is_visible()


def test_architecture_stages_link_to_the_tools_that_implement_them(visit):
    page = visit().open("/architecture")
    assert page.locator(".pipe__box").count() == 9
    page.click(".pipe__box--stretch a")
    page.wait_for_url("**/sensitivity")


# ----------------------------------------------------------------------------- the lab
def test_lab_runs_and_reports(visit):
    page = visit().open("/lab")
    assert page.locator("#results-empty").is_visible()
    run_tool(page)
    assert page.inner_text(".verdict__headline").strip() == "It just looked like it did."
    assert page.locator("#results-report .report__title").inner_text() == "One change, seed 2026"
    rows = page.locator("#results-report table.table--names tbody tr")
    assert rows.count() == 6 and "Naive before/after" in rows.nth(0).inner_text()
    assert "is-flagged" in rows.nth(0).get_attribute("class")
    assert page.locator(".flag").first.inner_text().strip() in {"Reliable", "Caution", "Unreliable"}

    # The table follows the value / lift switch.
    page.click("text=Lift over the old policy")
    assert "Covers the true lift" in page.locator("#results-report table.table--names thead").inner_text()

    # Every chart has a table twin.
    toggle = page.locator(".chart__head button[aria-controls]").first
    assert toggle.inner_text() == "Show as table"
    toggle.click()
    assert toggle.get_attribute("aria-expanded") == "true" and toggle.inner_text() == "Hide table"
    assert page.locator(".chart__table:not([hidden]) table").count() == 1

    # Hovering a row shows its numbers.
    page.locator(".chart__canvas .c-hit").first.hover()
    assert page.locator(".chart-tip:not([hidden])").first.is_visible()


def test_lab_rejects_out_of_range_settings_before_sending_anything(visit):
    page = visit().open("/lab")
    page.click("details[data-group='World'] > summary")
    page.fill("#f-n_rounds", "10")
    page.click("#run-button")
    error = page.locator("[data-field=n_rounds] .field__error")
    assert shown(page, "[data-field=n_rounds] .field__error") == "Logged rounds per period must be between 500 and 50,000."
    assert page.locator("#results-empty").is_visible()
    assert page.locator("#f-preset").input_value() == "custom"
    page.fill("#f-n_rounds", "1000")
    assert error.is_hidden()
    run_tool(page)


def test_closed_loop_shows_every_round(visit):
    page = visit().open("/lab")
    assert page.locator("details[data-group='Closed loop']").is_hidden()
    page.select_option("#f-preset", "closed-loop")
    assert page.locator("details[data-group='Closed loop']").is_visible()
    page.click("details[data-group='World'] > summary")
    page.fill("#f-n_rounds", "1500")
    run_tool(page)
    picker = page.locator(".report__picker .segmented button")
    assert picker.count() == 5
    picker.nth(2).click()
    assert picker.nth(2).get_attribute("aria-pressed") == "true"
    assert "Across deployment rounds" in page.inner_text("#results-report")


def test_run_again_on_a_fresh_seed_prefills_the_form(visit):
    session = visit()
    page = session.open("/lab")
    page.click("details[data-group='World'] > summary")
    page.fill("#f-n_rounds", "1200")
    run_tool(page)
    page.click("text=Run again on a fresh seed")
    page.wait_for_url("**/lab?from=*")
    page.wait_for_selector(".toast")
    assert page.input_value("#f-n_rounds") == "1200"
    assert page.input_value("#f-seed") != "2026"


# ----------------------------------------------------------------------------- the other tools
def test_benchmark_shows_progress_and_tests_the_claims(visit):
    page = visit().open("/benchmark")
    page.fill("#f-n_seeds", "5")
    page.fill("#f-n_deployments", "2")
    page.click("details[data-group='World'] > summary")
    page.fill("#f-n_rounds", "1000")
    page.click("#run-button")
    page.wait_for_selector("#results-progress:not([hidden])")
    assert page.locator("#progress-stages li").count() == 3
    page.wait_for_selector("#results-report .verdict__headline", timeout=90000)
    assert re.match(r"(All|\d of) 3 claims held\.", page.inner_text(".verdict__headline").strip())
    assert page.locator(".claims__item").count() == 3
    assert "Does the reliability flag predict failure?" in page.inner_text("#results-report")


def test_a_running_benchmark_can_be_cancelled(visit):
    page = visit().open("/benchmark")
    page.fill("#f-n_seeds", "50")
    page.fill("#f-n_deployments", "8")
    page.click("#run-button")
    page.wait_for_selector("#progress-stages .is-active .stages__message:has-text('Seed')")
    page.click("#cancel-button")
    page.wait_for_selector(".toast:has-text('Run cancelled.')")
    assert page.locator("#results-empty").is_visible()
    assert page.locator("#run-button").is_enabled()


def test_sensitivity_reports_the_critical_gamma(visit):
    page = visit().open("/sensitivity")
    page.click("details[data-group='World'] > summary")
    page.fill("#f-n_rounds", "1500")
    run_tool(page)
    assert "Γ" in page.inner_text(".verdict__headline")
    report = page.inner_text("#results-report")
    assert "Checking the bound against the planted answer" in report
    assert "Self-normalized IPW with the true propensities" in report


def test_real_logs_run_on_the_built_in_logs(visit):
    page = visit().open("/real-logs")
    page.wait_for_selector("#datasets-list table")
    assert page.locator("#datasets-list tbody tr").count() == 2
    assert page.locator("text=Sign in to upload your own logs").is_visible()
    run_tool(page)
    assert page.inner_text(".verdict__headline").strip() == "The estimate agrees with the observed click rate."
    assert "Shared logged-data contract" in page.inner_text("#results-report")

    # Asking for the reference policy without a reference log is caught on the form.
    page.select_option("#f-reference_dataset", "")
    page.select_option("#f-target_policy", "reference")
    page.click("#run-button")
    assert "Choose a reference log" in shown(page, "[data-field=reference_dataset] .field__error")


# ----------------------------------------------------------------------------- accounts, saved runs, sharing
def test_runs_follow_a_visitor_into_their_account_and_can_be_shared(visit):
    owner = visit()
    page = owner.open("/lab")
    page.click("details[data-group='World'] > summary")
    page.fill("#f-n_rounds", "1000")
    run_tool(page)

    page.goto("/runs", wait_until="networkidle")
    assert page.locator("#visitor-note").is_visible()
    assert page.locator(".runlist__item").count() == 1

    register(page, "owner@example.com")
    page.wait_for_selector(".runlist__item")
    assert page.locator(".runlist__item").count() == 1          # the run came along
    assert page.locator("#visitor-note").count() == 0
    assert page.locator(".site-nav >> text=Account").is_visible()

    page.click(".runlist__item a:has-text('Open')")
    page.wait_for_selector(".report__title")
    url = page.url

    # Rename, with notes.
    page.click("button:has-text('Rename')")
    page.fill("#edit-title", "Drift trap for the demo")
    page.fill("#edit-notes", "Shown to the judges.")
    page.click("dialog button[type=submit]")
    page.wait_for_selector(".toast:has-text('Changes saved.')")
    assert page.inner_text(".report__title") == "Drift trap for the demo"
    assert page.inner_text(".report__notes") == "Shown to the judges."

    # A stranger cannot see it until it is shared.
    stranger = visit()
    other = stranger.open(url)
    other.wait_for_selector("#run-missing:not([hidden])")

    page.click("button:has-text('Share')")
    page.click("button:has-text('Create a share link')")
    page.wait_for_selector(".share input[readonly]")
    assert page.input_value(".share input[readonly]") == url

    other.reload(wait_until="networkidle")
    other.wait_for_selector(".report__title")
    assert other.inner_text(".report__title") == "Drift trap for the demo"
    assert other.locator("button:has-text('Rename')").count() == 0
    assert other.locator("button:has-text('Delete')").count() == 0

    page.click("button:has-text('Stop sharing')")
    page.wait_for_selector(".toast:has-text('Sharing stopped')")
    other.reload(wait_until="networkidle")
    other.wait_for_selector("#run-missing:not([hidden])")

    # Delete it.
    page.click("button:has-text('Delete')")
    page.click("dialog button:has-text('Delete this run')")
    page.wait_for_url("**/runs")
    page.wait_for_selector(".empty")
    assert "No runs yet" in page.inner_text(".empty")


def test_sign_in_sign_out_and_account_settings(visit):
    session = visit()
    page = session.page
    register(page, "settings@example.com", name="Grace Hopper")

    page.goto("/account", wait_until="networkidle")
    page.fill("#profile-form #f-name", "Grace B. Hopper")
    page.click("#profile-form button[type=submit]")
    page.wait_for_selector(".toast:has-text('Name saved.')")

    page.fill("#f-current_password", "wrong password")
    page.fill("#f-new_password", "a brand new passphrase")
    page.click("#password-form button[type=submit]")
    assert "not your current password" in shown(page, "[data-field=current_password] .field__error")
    page.fill("#f-current_password", PASSWORD)
    page.click("#password-form button[type=submit]")
    page.wait_for_selector(".toast:has-text('Password changed.')")

    page.click("[data-sign-out]")
    page.wait_for_url(re.compile(r"/$"))
    page.goto("/account", wait_until="networkidle")
    assert "/sign-in" in page.url                               # the account page needs a session

    page.fill("#f-email", "settings@example.com")
    page.fill("#f-password", PASSWORD)
    page.click("#auth-form button[type=submit]")
    assert "Email or password is incorrect." in shown(page, "[data-form-error]")
    page.fill("#f-password", "a brand new passphrase")
    page.click("#auth-form button[type=submit]")
    page.wait_for_url("**/account")

    page.fill("#delete-form #f-password", "a brand new passphrase")
    page.click("#delete-form button[type=submit]")
    page.wait_for_url(re.compile(r"/$"))
    assert page.locator(".site-nav >> text=Sign in").count() == 1


def test_account_forms_validate_in_the_browser(visit):
    page = visit().open("/create-account")
    page.click("#auth-form button[type=submit]")
    assert shown(page, "[data-field=name] .field__error") == "Enter your name."
    assert "email address" in page.inner_text("[data-field=email] .field__error")
    assert page.inner_text("[data-field=password] .field__error") == "Use at least 10 characters."
    assert page.evaluate("document.activeElement.id") == "f-name"       # focus lands on the first problem


# ----------------------------------------------------------------------------- uploads
def test_upload_a_log_evaluate_it_and_delete_it(visit, tmp_path):
    frames = generate_demo_logs(n=2500, seed=21)
    upload = tmp_path / "bts_sample.csv"
    upload.write_bytes(demo_csv_bytes(frames["bts"]))
    broken = tmp_path / "broken.csv"
    broken.write_text("a,b\n1,2\n")

    page = visit().page
    register(page, "uploader@example.com")
    page.goto("/real-logs", wait_until="networkidle")
    page.wait_for_selector("#datasets-list table")

    page.set_input_files("#f-file", str(broken))
    page.click("#upload-form button[type=submit]")
    page.wait_for_selector("#upload-form [data-field=file] .field__error:not([hidden])")
    assert "Required columns are missing" in page.inner_text("#upload-form [data-field=file] .field__error")

    page.set_input_files("#f-file", str(upload))
    page.fill("#upload-form #f-name", "My bts sample")
    page.fill("#f-policy", "bts")
    page.click("#upload-form button[type=submit]")
    page.wait_for_selector(".toast:has-text('My bts sample')")
    assert page.locator("#datasets-list tbody tr").count() == 3
    assert "My bts sample" in page.locator("#f-logged_dataset option:checked").inner_text()   # selected for you

    run_tool(page)
    assert "My bts sample" in page.inner_text(".report__title")

    page.click("#datasets-list button:has-text('Delete')")
    page.click("dialog button:has-text('Delete this log')")
    page.wait_for_selector(".toast:has-text('Log deleted.')")
    assert page.locator("#datasets-list tbody tr").count() == 2


# ----------------------------------------------------------------------------- contact and the team inbox
def test_contact_form_reaches_the_team_inbox(visit):
    page = visit().open("/contact")
    page.click("#contact-form button[type=submit]")
    assert shown(page, "[data-field=topic] .field__error") == "Choose what your message is about."
    page.fill("#f-name", "Katherine Johnson")
    page.fill("#f-email", "katherine@example.com")
    page.select_option("#f-topic", "reproduce")
    page.fill("#f-message", "I ran the drift scenario on seed 7 and got a different verdict.")
    page.click("#contact-form button[type=submit]")
    page.wait_for_selector("#contact-done:not([hidden])")
    assert "Message sent" in page.inner_text("#contact-done")

    member = visit().page
    register(member, "member@example.com")
    member.goto("/team-inbox")
    assert "This page does not exist" in member.inner_text("h1")           # members cannot see the inbox

    lead = visit().page
    register(lead, "lead@example.com", name="Team Lead")
    assert lead.locator(".site-nav >> text=Inbox").is_visible()
    lead.goto("/team-inbox", wait_until="networkidle")
    lead.wait_for_selector(".message")
    card = lead.locator(".message").first
    assert "Katherine Johnson" in card.inner_text() and "Reproducing a result" in card.inner_text()
    card.locator("button:has-text('Mark as read')").click()
    lead.wait_for_selector(".toast:has-text('Marked as read.')")
    lead.click("#status-filter button[data-status=new]")
    lead.wait_for_selector("#messages .empty")
    assert "New messages" in lead.inner_text("#overview")


# ----------------------------------------------------------------------------- every remaining control
def api_post(page, path, body):
    """Call the API with the page's own session, as the page's scripts would."""
    token = page.request.get("/api/session").json()["csrf_token"]
    return page.request.post(path, data=body, headers={"X-CSRF-Token": token})


def test_new_seed_and_reset_buttons(visit):
    page = visit().open("/lab")
    page.click("[data-new-seed]")
    seed = page.input_value("#f-seed")
    assert seed != "2026" and 1 <= int(seed) <= 999999
    assert page.input_value("#f-preset") == "drift-trap"          # a new seed is not a new scenario

    page.click("details[data-group='World'] > summary")
    page.fill("#f-drift", "1.5")
    assert page.input_value("#f-preset") == "custom"
    page.click("#reset-button")
    page.wait_for_selector(".toast:has-text('Settings reset.')")
    assert page.input_value("#f-drift") == "0.6" and page.input_value("#f-preset") == "drift-trap"
    assert page.input_value("#f-seed") == seed                    # the seed you chose is kept


def test_report_downloads_and_copy_link(visit):
    session = visit()
    session.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page = session.open("/lab")
    page.click("details[data-group='World'] > summary")
    page.fill("#f-n_rounds", "1000")
    run_tool(page)
    with page.expect_download() as csv_download:
        page.click(".report__actions a:has-text('CSV')")
    assert csv_download.value.suggested_filename.endswith(".csv")
    assert open(csv_download.value.path()).readline().startswith("round,estimator,estimate")
    with page.expect_download() as json_download:
        page.click(".report__actions a:has-text('JSON')")
    assert json_download.value.suggested_filename.endswith(".json")

    page.click("button:has-text('Share')")
    page.click("button:has-text('Create a share link')")
    page.click("button:has-text('Copy link')")
    page.wait_for_selector(".toast:has-text('Link copied.')")
    assert page.evaluate("navigator.clipboard.readText()") == page.input_value(".share input[readonly]")

    page.click("text=Open this run on its own page")
    page.wait_for_selector("h1.report__title")
    assert page.inner_text("h1.report__title") == "One change, seed 2026"


def test_benchmark_flag_chart_switches_estimator(visit):
    page = visit().open("/benchmark")
    page.fill("#f-n_seeds", "5")
    page.fill("#f-n_deployments", "2")
    page.click("details[data-group='World'] > summary")
    page.fill("#f-n_rounds", "1000")
    run_tool(page)
    picker = page.locator(".segmented[aria-label='Estimator'] button")
    assert picker.count() == 3
    picker.nth(2).click()
    assert picker.nth(2).get_attribute("aria-pressed") == "true"
    page.wait_for_selector(".chart__title:has-text('Doubly robust: relative error against effective sample size')")


def test_saved_runs_can_be_filtered_searched_and_paged(visit):
    page = visit().open("/runs")
    small = {"n_rounds": 500, "n_bootstrap": 100}
    for i in range(22):
        response = api_post(page, "/api/runs", {"kind": "simulation", "config": {**small, "seed": i + 1},
                                                 "title": f"Batch run {i + 1:02d}"})
        job = response.json()["job"]
        while job["status"] in ("queued", "running"):
            page.wait_for_timeout(40)
            job = page.request.get(f"/api/jobs/{job['id']}").json()["job"]
        assert job["status"] == "succeeded"
    assert api_post(page, "/api/runs", {"kind": "sensitivity", "config": {"n_rounds": 500, "n_bootstrap": 100},
                                        "title": "The odd one out"}).status == 202
    page.wait_for_timeout(600)
    page.reload(wait_until="networkidle")
    page.wait_for_selector(".runlist__item")
    assert page.locator(".runlist__item").count() == 20
    assert page.inner_text("#pager-text") == "Page 1 of 2, 23 runs"
    assert page.locator("#pager-prev").is_disabled()
    page.click("#pager-next")
    page.wait_for_function("() => document.getElementById('pager-text').textContent.startsWith('Page 2')")
    assert page.locator(".runlist__item").count() == 3

    page.select_option("#filter-kind", "sensitivity")
    page.wait_for_function("() => document.querySelectorAll('.runlist__item').length === 1")
    assert "The odd one out" in page.inner_text(".runlist__item")
    page.select_option("#filter-kind", "")
    page.fill("#filter-q", "run 07")
    page.wait_for_selector(".runlist__title:has-text('Batch run 07')")
    assert page.locator(".runlist__item").count() == 1
    page.fill("#filter-q", "nothing matches this")
    page.wait_for_selector(".empty:has-text('No runs match these filters')")
    page.click("button:has-text('Clear filters')")
    page.wait_for_function("() => document.querySelectorAll('.runlist__item').length === 20")

    page.click(".runlist__item:has-text('Batch run 22') >> text=Run again")
    page.wait_for_url("**/lab?from=*")
    page.wait_for_selector(".toast")
    assert page.input_value("#f-n_rounds") == "500"


def test_contact_form_can_send_a_second_message_and_the_inbox_can_archive_and_delete(visit):
    page = visit().open("/contact")
    page.fill("#f-name", "Dorothy Vaughan")
    page.fill("#f-email", "dorothy@example.com")
    page.select_option("#f-topic", "data")
    page.fill("#f-message", "Can I evaluate logs from my own recommender with this?")
    page.click("#contact-form button[type=submit]")
    page.wait_for_selector("#contact-done:not([hidden])")
    page.click("#contact-again")
    assert page.locator("#contact-form").is_visible() and page.input_value("#f-message") == ""
    assert page.input_value("#f-name") == "Dorothy Vaughan"       # no need to retype who you are

    lead = visit().page
    lead.goto("/sign-in", wait_until="networkidle")
    lead.fill("#f-email", "lead@example.com")
    lead.fill("#f-password", PASSWORD)
    lead.click("#auth-form button[type=submit]")
    try:
        lead.wait_for_url("**/runs", timeout=4000)
    except Exception:                                             # this test ran first: the lead is not registered yet
        register(lead, "lead@example.com", name="Team Lead")
    lead.goto("/team-inbox", wait_until="networkidle")
    card = lead.locator(".message:has-text('Dorothy Vaughan')")
    card.locator("button:has-text('Archive')").click()
    lead.wait_for_selector(".toast:has-text('Archived.')")
    lead.click("#status-filter button[data-status=archived]")
    card = lead.locator(".message:has-text('Dorothy Vaughan')")
    card.wait_for()
    assert card.locator("button:has-text('Archive')").count() == 0
    card.locator("button:has-text('Move back to read')").click()
    lead.wait_for_selector(".toast:has-text('Moved back to read.')")
    lead.click("#status-filter button[data-status=read]")
    card = lead.locator(".message:has-text('Dorothy Vaughan')")
    card.wait_for()
    card.locator("button:has-text('Mark as new')").click()
    lead.wait_for_selector(".toast:has-text('Marked as new.')")
    lead.click("#status-filter button[data-status='']")
    card = lead.locator(".message:has-text('Dorothy Vaughan')")
    card.wait_for()
    lead.once("dialog", lambda dialog: dialog.accept())
    card.locator("button:has-text('Delete')").click()
    lead.wait_for_selector(".toast:has-text('Message deleted.')")
    assert lead.locator(".message:has-text('Dorothy Vaughan')").count() == 0


def test_every_link_on_every_page_leads_somewhere(visit):
    """Crawl the site signed out and signed in as a team member; no internal link may be broken."""
    session = visit()
    page = session.page
    seen, broken = set(), []

    def crawl(start):
        queue = list(start)
        while queue:
            path = queue.pop()
            if path in seen:
                continue
            seen.add(path)
            response = page.request.get(path, max_redirects=5)
            if response.status >= 400:
                broken.append(f"{path} -> {response.status}")
                continue
            if "text/html" not in response.headers.get("content-type", ""):
                continue
            page.goto(path, wait_until="networkidle")
            for href in page.eval_on_selector_all("a[href]", "els => els.map(a => a.getAttribute('href'))"):
                if href.startswith("/") and not href.startswith("//"):
                    queue.append(href.split("#")[0])
                elif not href.startswith(("mailto:", "#")):
                    broken.append(f"{path} has an off-site or malformed link: {href}")

    crawl(["/"])
    register(page, "crawler-lead@example.com")
    crawl(["/", "/account", "/runs", "/real-logs"])
    assert not broken, broken
    for expected in ("/", "/approach", "/architecture", "/contact", "/api-reference", "/lab", "/benchmark",
                     "/sensitivity", "/real-logs", "/runs", "/sign-in", "/create-account", "/account",
                     "/api/datasets/template.csv", "/api/datasets/demo/bts.csv"):
        assert any(path.split("?")[0] == expected for path in seen), f"nothing links to {expected}"
