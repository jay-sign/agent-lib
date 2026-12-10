"""
Browser Tools for AI Agent

Provides browser automation capabilities via Playwright:
- Navigate to URLs, interact with elements (click, type, select)
- Extract structured page snapshots (actions, content, sections)
- Take screenshots, scroll, evaluate JS
- Persistent browser session (launch once, reuse across calls)

Uses Chrome binary from ../browsers/chrome-win64/chrome.exe

Usage:
    from agents.tools.browser_tools import browser_tools
    agent.tools.include(browser_tools)
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from agent_lib import ToolCollection

# ─────────────────────────────────────────────
# Import extraction engine from page_snapshot_tool
# ─────────────────────────────────────────────
try:
    from .page_snapshot_tool import (
        EXTRACT_JS,
        _smart_wait,
        _try_dismiss_cookies,
        _get_page_info,
        _capture_screenshot,
        _post_process,
        _classify_error,
        _error_response,
        # Config constants
        MAX_ACTIONS,
        MAX_CONTENT_ITEMS,
        LABEL_MAX_LENGTH,
        SECTION_LABEL_MAX,
        HEADING_MAX_LENGTH,
        PARA_MAX_LENGTH,
        PARA_MIN_LENGTH,
        ALERT_MAX_LENGTH,
        LABEL_CONTENT_MAX,
        CAPTION_MAX_LENGTH,
        LIST_ITEM_MAX_LENGTH,
        DT_DD_MAX_LENGTH,
        INPUT_VALUE_MAX,
        SHORT_TEXT_MIN,
        DEFAULT_VIEWPORT,
        FMT_LABEL_MAX,
        FMT_HREF_MAX,
        FMT_VALUE_MAX,
        FMT_CONTENT_TEXT_MAX,
    )
    _HAS_SNAPSHOT = True
except ImportError:
    print("Page snapshot tool not found. Disabling snapshot tools.")
    _HAS_SNAPSHOT = False


# ─────────────────────────────────────────────
# Playwright import
# ─────────────────────────────────────────────
try:
    from playwright.async_api import async_playwright, Page, Browser, BrowserContext
    _HAS_PLAYWRIGHT = True
except ImportError:
    _HAS_PLAYWRIGHT = False


# ═════════════════════════════════════════════
# Snapshot to String
# ═════════════════════════════════════════════
def _snapshot_to_str(snapshot: dict) -> str:
    """Convert snapshot dict to a full JSON string. No truncation."""
    return json.dumps(snapshot, indent=2, ensure_ascii=False, default=str)


# ═════════════════════════════════════════════
# Browser Session Manager
# ═════════════════════════════════════════════
class BrowserSession:
    """
    Persistent browser session for agent use.

    Manages a single Playwright browser instance and page.
    Launch once, reuse across multiple tool calls.
    """

    def __init__(
        self,
        headless: bool = False,
        viewport: dict | None = None,
        browser_path: str | None = None,
    ):
        self.headless = headless
        self.viewport = viewport or (DEFAULT_VIEWPORT if _HAS_SNAPSHOT else {"width": 1280, "height": 720})
        self.browser_path = browser_path

        self._pw = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._launched = False

        # Last snapshot cache (for action ID resolution)
        self._last_snapshot: dict | None = None
        self._action_map: dict[str, str] = {}  # action_id -> selector

    @property
    def page(self) -> Page | None:
        return self._page

    @property
    def is_open(self) -> bool:
        return self._launched and self._page is not None

    async def _launch(self):
        """Launch the browser."""
        if self._launched:
            return

        self._pw = await async_playwright().start()

        # Resolve browser path
        if self.browser_path:
            bp = Path(self.browser_path).resolve()
        else:
            bp = Path("../browsers/chrome-win64/chrome.exe").resolve()
            if not bp.exists():
                # Fallback: try relative to the Test directory
                bp = Path(__file__).parent / "thirdparty" / "browsers" / "chrome-win64" / "chrome.exe"
                bp = bp.resolve()

        # Stealth args to reduce bot detection
        stealth_args = [
            "--disable-blink-features=AutomationControlled",
            "--disable-infobars",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-popup-blocking",
            "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
        ]

        launch_args = {
            "headless": self.headless,
            "args": stealth_args,
        }
        if bp.exists():
            launch_args["executable_path"] = str(bp)

        self._browser = await self._pw.chromium.launch(**launch_args)
        self._context = await self._browser.new_context(
            viewport=self.viewport,
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
        )
        self._page = await self._context.new_page()

        # Remove navigator.webdriver flag (key stealth measure)
        await self._page.add_init_script("""
            Object.defineProperty(navigator, 'webdriver', { get: () => undefined });
        """)

        self._launched = True

    async def _ensure_browser(self):
        """Ensure the browser is launched."""
        if not self._launched:
            await self._launch()

    async def _close(self):
        """Close the browser."""
        if self._context:
            await self._context.close()
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None
        self._launched = False
        self._last_snapshot = None
        self._action_map = {}

    def _resolve_selector(self, selector_or_id: str) -> str:
        """
        Resolve an action ID (e.g. 'a5') to its CSS selector,
        or return the input as-is if it's already a selector.
        """
        if re.match(r'^a\d+$', selector_or_id) and selector_or_id in self._action_map:
            return self._action_map[selector_or_id]
        return selector_or_id

    def _build_action_map(self, snapshot: dict):
        """Build action_id -> selector map from a snapshot."""
        self._action_map = {}
        for action in snapshot.get("actions", []):
            aid = action.get("id", "")
            selector = action.get("selector", "")
            if aid and selector:
                self._action_map[aid] = selector

    async def _extract_snapshot(self) -> dict:
        """Extract a page snapshot using the EXTRACT_JS engine."""
        if not _HAS_SNAPSHOT:
            return {"error": {"type": "missing_dependency", "message": "page_snapshot_tool not found"}}

        page = self._page
        config = {
            "maxActions": MAX_ACTIONS,
            "maxContent": MAX_CONTENT_ITEMS,
            "labelMax": LABEL_MAX_LENGTH,
            "sectionLabelMax": SECTION_LABEL_MAX,
            "headingMax": HEADING_MAX_LENGTH,
            "paraMax": PARA_MAX_LENGTH,
            "paraMin": PARA_MIN_LENGTH,
            "alertMax": ALERT_MAX_LENGTH,
            "labelContentMax": LABEL_CONTENT_MAX,
            "captionMax": CAPTION_MAX_LENGTH,
            "listItemMax": LIST_ITEM_MAX_LENGTH,
            "dtDdMax": DT_DD_MAX_LENGTH,
            "inputValueMax": INPUT_VALUE_MAX,
            "shortMin": SHORT_TEXT_MIN,
        }

        extracted = await page.evaluate(EXTRACT_JS, config)
        page_info = await _get_page_info(page)
        processed = _post_process(extracted, page_info.get("url", ""))

        result = {"page": page_info}

        if processed["sections"]:
            result["sections"] = processed["sections"]

        result["actions"] = processed["actions"]
        result["primaryActionCount"] = processed["primaryActionCount"]
        result["totalActionCount"] = processed["totalActionCount"]

        if processed["footerLinks"]:
            result["footerLinks"] = processed["footerLinks"]
            result["footerLinkCount"] = processed["footerLinkCount"]

        if processed["content"]:
            result["content"] = processed["content"]

        # Cache for action ID resolution
        self._last_snapshot = result
        self._build_action_map(result)

        return result


# ═════════════════════════════════════════════
# Global Session
# ═════════════════════════════════════════════
_session = BrowserSession()


def _cleanup():
    """Auto-close browser on process exit."""
    global _browser_loop
    # Importing tools alone must not create event-loop resources at shutdown.
    if not _session.is_open and _browser_loop is None:
        return
    if _session.is_open:
        try:
            if _browser_loop and not _browser_loop.is_closed():
                _browser_loop.run_until_complete(_session._close())
            else:
                loop = asyncio.new_event_loop()
                loop.run_until_complete(_session._close())
                loop.close()
        except Exception:
            pass
    # Keep a fresh event loop alive so asyncio subprocess __del__
    # doesn't crash with "Event loop is closed" on Windows.
    if sys.platform == "win32":
        asyncio.set_event_loop(asyncio.new_event_loop())

atexit.register(_cleanup)

# ═════════════════════════════════════════════
# Persistent Event Loop for Browser Operations
# ═════════════════════════════════════════════
# Playwright ties its connection to the event loop it was started on.
# The Agent's API calls use asyncio.run() which creates/destroys loops.
# We keep a single dedicated loop so Playwright's connection survives.
_browser_loop: asyncio.AbstractEventLoop | None = None


def _run(coro):
    """Run an async coroutine on the persistent browser event loop."""
    global _browser_loop
    if _browser_loop is None or _browser_loop.is_closed():
        _browser_loop = asyncio.new_event_loop()
    return _browser_loop.run_until_complete(coro)


# ═════════════════════════════════════════════
# Tool Collection
# ═════════════════════════════════════════════
browser_tools = ToolCollection()


@browser_tools
def browser_navigate(
    url: str,
    dismiss_cookies: bool = False,
) -> str:
    """
    Navigate to a URL and return the page snapshot.

    Opens the browser if not already open. Returns a structured
    snapshot with all interactive elements (actions) and content.

    Args:
        url: URL to navigate to (must start with http:// or https://)
        dismiss_cookies: Attempt to dismiss cookie banners (default False)

    Returns:
        Page snapshot with actions, content, and sections
    """
    if not url or not url.startswith(('http://', 'https://')):
        return "[ERROR] URL must start with http:// or https://"

    async def _nav():
        await _session._ensure_browser()
        page = _session._page

        try:
            response = await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await _smart_wait(page)

            status = response.status if response else None
            if status and status >= 400:
                return f"[ERROR] HTTP {status}"

            if dismiss_cookies:
                await _try_dismiss_cookies(page)

            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)

        except Exception as e:
            return f"[ERROR] Navigation failed: {e}"

    return _run(_nav())


@browser_tools
def browser_click(selector: str) -> str:
    """
    Click an element on the page.

    Supports action IDs from the snapshot (e.g. 'a5') or CSS selectors.
    Auto-scrolls into view if the element is not visible.
    Returns a fresh page snapshot after the click.

    Args:
        selector: Action ID (e.g. 'a5') or CSS selector

    Returns:
        Updated page snapshot after click
    """
    async def _click():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        resolved = _session._resolve_selector(selector)
        page = _session._page

        try:
            # Scroll into view first to avoid "not visible" errors
            try:
                await page.locator(resolved).first.scroll_into_view_if_needed(timeout=3000)
            except Exception:
                pass

            # Try click with force=False first, then force=True as fallback
            try:
                await page.click(resolved, timeout=5000)
            except Exception:
                await page.click(resolved, timeout=5000, force=True)

            # Smart wait: detect navigation or just settle
            try:
                await page.wait_for_load_state("domcontentloaded", timeout=3000)
            except Exception:
                await page.wait_for_timeout(300)

            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)

        except Exception as e:
            return f"[ERROR] Click failed on '{selector}': {e}"

    return _run(_click())


@browser_tools
def browser_type(
    selector: str,
    text: str,
    clear_first: bool = True,
    press_enter: bool = False,
) -> str:
    """
    Type text into an input field.

    Supports action IDs from the snapshot (e.g. 'a3') or CSS selectors.
    Returns a fresh page snapshot after typing.

    Args:
        selector: Action ID (e.g. 'a3') or CSS selector
        text: Text to type
        clear_first: Clear the field before typing (default True)
        press_enter: Press Enter after typing (default False)

    Returns:
        Updated page snapshot after typing
    """
    async def _type():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        resolved = _session._resolve_selector(selector)
        page = _session._page

        try:
            # Click the input first to focus it
            try:
                await page.click(resolved, timeout=3000)
            except Exception:
                pass

            if clear_first:
                await page.fill(resolved, text, timeout=5000)
            else:
                await page.type(resolved, text, timeout=5000)

            if press_enter:
                await page.press(resolved, "Enter")
                # Smart wait: detect the page navigation instead of fixed delay
                try:
                    await page.wait_for_load_state("domcontentloaded", timeout=8000)
                except Exception:
                    await page.wait_for_timeout(300)
            else:
                await page.wait_for_timeout(200)

            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)

        except Exception as e:
            return f"[ERROR] Type failed on '{selector}': {e}"

    return _run(_type())


@browser_tools
def browser_select(selector: str, value: str) -> str:
    """
    Select an option from a dropdown.

    Args:
        selector: Action ID (e.g. 'a7') or CSS selector for the <select> element
        value: Option value or visible text to select

    Returns:
        Updated page snapshot after selection
    """
    async def _select():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        resolved = _session._resolve_selector(selector)
        page = _session._page

        try:
            # Try by value first, then by label
            try:
                await page.select_option(resolved, value=value, timeout=5000)
            except Exception:
                await page.select_option(resolved, label=value, timeout=5000)

            await page.wait_for_timeout(200)
            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)

        except Exception as e:
            return f"[ERROR] Select failed on '{selector}': {e}"

    return _run(_select())


@browser_tools
def browser_hover(selector: str) -> str:
    """
    Hover over an element.

    Args:
        selector: Action ID (e.g. 'a2') or CSS selector

    Returns:
        Updated page snapshot after hover
    """
    async def _hover():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        resolved = _session._resolve_selector(selector)
        page = _session._page

        try:
            await page.hover(resolved, timeout=5000)
            await page.wait_for_timeout(200)
            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)

        except Exception as e:
            return f"[ERROR] Hover failed on '{selector}': {e}"

    return _run(_hover())


@browser_tools
def browser_scroll(direction: str = "down", amount: int = 500) -> str:
    """
    Scroll the page.

    Args:
        direction: 'up', 'down', 'top', or 'bottom'
        amount: Pixels to scroll (default 500, ignored for 'top'/'bottom')

    Returns:
        Updated page snapshot after scrolling
    """
    async def _scroll():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        page = _session._page

        try:
            if direction == "top":
                await page.evaluate("window.scrollTo(0, 0)")
            elif direction == "bottom":
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            elif direction == "up":
                await page.evaluate(f"window.scrollBy(0, -{amount})")
            else:  # down
                await page.evaluate(f"window.scrollBy(0, {amount})")

            await page.wait_for_timeout(200)
            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)

        except Exception as e:
            return f"[ERROR] Scroll failed: {e}"

    return _run(_scroll())


@browser_tools
def browser_snapshot() -> str:
    """
    Get a snapshot of the current page state.

    Returns all interactive elements (actions) and visible content
    without performing any action. Use this to re-read the page.

    Returns:
        Current page snapshot
    """
    async def _snap():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        try:
            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)
        except Exception as e:
            return f"[ERROR] Snapshot failed: {e}"

    return _run(_snap())


@browser_tools
def browser_screenshot(full_page: bool = False) -> dict:
    """
    Capture a screenshot of the current page.

    Saves the screenshot to a temp file and returns it as an attached image
    so the model can actually see it (not just receive base64 text).

    Args:
        full_page: Capture the full scrollable page (default: viewport only)

    Returns:
        ToolResponse with the screenshot image attached
    """
    import tempfile
    from agent_lib import ToolResponse

    async def _shot():
        if not _session.is_open:
            return {"error": "No browser session. Use browser_navigate first."}

        try:
            data = await _session._page.screenshot(full_page=full_page, type="png")

            # Save to temp file so the Agent framework sends it as a real image
            tmp = Path(tempfile.gettempdir()) / f"browser_screenshot_{int(time.time())}.png"
            tmp.write_bytes(data)

            return ToolResponse(
                output=f"Screenshot captured ({len(data)} bytes). The image is attached below.",
                files=[str(tmp)]
            )
        except Exception as e:
            return {"error": str(e)}

    return _run(_shot())


@browser_tools
def browser_back() -> str:
    """
    Go back in browser history.

    Returns:
        Updated page snapshot
    """
    async def _back():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        try:
            await _session._page.go_back(timeout=30000)
            await _smart_wait(_session._page)
            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)
        except Exception as e:
            return f"[ERROR] Back navigation failed: {e}"

    return _run(_back())


@browser_tools
def browser_forward() -> str:
    """
    Go forward in browser history.

    Returns:
        Updated page snapshot
    """
    async def _fwd():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        try:
            await _session._page.go_forward(timeout=30000)
            await _smart_wait(_session._page)
            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)
        except Exception as e:
            return f"[ERROR] Forward navigation failed: {e}"

    return _run(_fwd())


@browser_tools
def browser_wait(ms: int = 2000) -> str:
    """
    Wait for a specified time, then return the page snapshot.

    Useful for waiting for dynamic content to load.

    Args:
        ms: Milliseconds to wait (default 2000, max 30000)

    Returns:
        Updated page snapshot after waiting
    """
    async def _wait():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        wait_time = min(ms, 30000)
        try:
            await _session._page.wait_for_timeout(wait_time)
            snapshot = await _session._extract_snapshot()
            return _snapshot_to_str(snapshot)
        except Exception as e:
            return f"[ERROR] Wait failed: {e}"

    return _run(_wait())


@browser_tools
def browser_evaluate(js: str) -> str:
    """
    Execute JavaScript on the current page.

    Args:
        js: JavaScript code to evaluate

    Returns:
        Result of the JavaScript evaluation
    """
    async def _eval():
        if not _session.is_open:
            return "[ERROR] No browser session. Use browser_navigate first."

        try:
            result = await _session._page.evaluate(js)
            if result is None:
                return "executed (no return value)"
            return json.dumps(result, indent=2, default=str) if isinstance(result, (dict, list)) else str(result)
        except Exception as e:
            return f"[ERROR] JS evaluation failed: {e}"

    return _run(_eval())


@browser_tools
def browser_close() -> str:
    """
    Close the browser session.

    Shuts down the browser completely. A new session will be
    created automatically on the next browser_navigate call.

    Returns:
        Confirmation message
    """
    async def _close():
        if not _session.is_open:
            return "No browser session to close."
        try:
            await _session._close()
            return "Browser session closed."
        except Exception as e:
            return f"[ERROR] Close failed: {e}"

    return _run(_close())
