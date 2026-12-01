"""Browser tests for the dashboard (/play) and the front page (/).

They start the real server on a free port and drive it with Playwright.
Skipped when Playwright or a browser is not installed.

    pip install -e ".[dev]" && playwright install chromium
    python -m pytest tests/e2e

Set ATI_E2E_CHANNEL=chrome to use an installed Google Chrome instead.
"""

import os
import socket
import threading
import time

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def base_url():
    import uvicorn

    from server.app import app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started:
        if time.time() > deadline:
            pytest.fail("server did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as p:
        try:
            b = p.chromium.launch(channel=os.environ.get("ATI_E2E_CHANNEL") or None)
        except Exception as exc:  # no browser installed
            pytest.skip(f"no browser available: {exc}")
        yield b
        b.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 1440, "height": 900})
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    yield page
    context.close()
    assert errors == [], errors


def step_number(page) -> int:
    return int(page.text_content("#step-figure"))


def test_dashboard_manual_control(page, base_url):
    page.goto(f"{base_url}/play?task=emergency_response&seed=4")
    page.wait_for_selector("#conn[data-state='live']")
    page.wait_for_function("!document.querySelector('[data-phase]').disabled")
    # a key pressed while the previous step is still in flight is ignored, so wait between keys
    page.keyboard.press("n")
    page.wait_for_function("Number(document.querySelector('#step-figure').textContent) === 1")
    page.keyboard.press("e")
    page.wait_for_function("Number(document.querySelector('#step-figure').textContent) === 2")
    assert page.locator("#board-body tr").count() == 4
    assert page.locator("#chart .c-bar").count() == 2


def test_dashboard_policy_plays_a_full_episode(page, base_url):
    page.goto(f"{base_url}/play?task=incident&seed=2&mode=auto&policy=adaptive")
    page.wait_for_selector("#conn[data-state='live']")
    page.select_option("#speed", "80")
    page.click("#play")
    page.wait_for_selector("#result:not([hidden])", timeout=60_000)
    score = float(page.text_content("#result-score"))
    assert 0 < score < 1
    assert step_number(page) == 60
    assert "task=incident" in page.url and "policy=adaptive" in page.url


def test_front_page_switcher_and_links(page, base_url):
    page.goto(base_url)
    assert page.locator("h1").inner_text().startswith("Run the lights.")
    page.focus("#tab-fixed")
    page.keyboard.press("ArrowRight")
    assert page.get_attribute("#tab-adaptive", "aria-selected") == "true"
    assert page.is_hidden("#panel-fixed")
    assert page.is_visible("#panel-adaptive")
    assert page.get_attribute(".hero .btn--primary", "href") == "/play"


def test_front_page_images_load_and_fit_a_phone(browser, base_url):
    context = browser.new_context(viewport={"width": 375, "height": 812}, is_mobile=True)
    page = context.new_page()
    page.goto(base_url)
    for y in range(0, 9000, 700):
        page.evaluate(f"window.scrollTo(0, {y})")
        page.wait_for_timeout(50)
    page.wait_for_load_state("networkidle")
    broken = page.evaluate(
        "Array.from(document.images).filter(i => i.offsetParent && !(i.complete && i.naturalWidth)).map(i => i.src)"
    )
    assert broken == []
    assert page.evaluate("document.documentElement.scrollWidth") <= 375
    context.close()


def test_front_page_works_without_javascript(browser, base_url):
    context = browser.new_context(java_script_enabled=False)
    page = context.new_page()
    page.goto(base_url)
    assert page.locator(".switch__panel:visible").count() == 2
    assert page.locator(".pinned__shot:visible").count() == page.locator(".pinned__shot").count()
    context.close()
