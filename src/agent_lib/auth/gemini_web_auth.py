"""
Gemini Web Authentication & Session Bootstrap
==============================================
Zero-configuration anonymous session bootstrap for `gemini.google.com` plus
optional browser-cookie credential management in `agent_lib/.credentials/gemini_web/`.

Anonymous usage requires no setup: `bootstrap_session()` acquires fresh
session cookies and live `WIZ_global_data` parameters from `/app`.
Signed-in cookie credentials are completely optional (used only if provided or
explicitly saved for login-gated features such as `4 Neon`, `4 Carbon`, or
`generate_image()`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Union

import requests

CREDS_DIR = Path(__file__).resolve().parent.parent / ".credentials" / "gemini_web"
_BASE_URL = "https://gemini.google.com"
_DEFAULT_BUILD = "boq_gemini-web-uiserver_20261204.08_p0"
_DEFAULT_UPLOAD_URL = "https://push.clients6.google.com/upload/"
_DEFAULT_PUSH_ID = "feeds/mcudyrk2a4khkz"
_DEFAULT_CLIENT_PCTX = "CgcSBWjK7pYx"
_DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/138.0.0.0 Safari/537.36"
)

_AUTH_COOKIE_KEYS = ("__Secure-1PSID", "__Secure-3PSID", "SID", "SAPISID")
_WIZ_RE = re.compile(r"window\.WIZ_global_data\s*=\s*(\{.*?\});\s*</script>", re.DOTALL)
_SNLM0E_RE = re.compile(r'"SNlM0e"\s*:\s*"([^"]+)"')
_CFB2H_RE = re.compile(r'"cfb2h"\s*:\s*"([^"]+)"')
_FDRFJE_RE = re.compile(r'"FdrFJe"\s*:\s*"([^"]+)"')


@dataclass
class GeminiWebCredential:
    """Credential holder for Gemini Web (supports anonymous or cookie-authenticated sessions)."""

    email: str = "anonymous"
    cookies: dict[str, str] = field(default_factory=dict)
    at_token: str = ""
    build_label: str = _DEFAULT_BUILD
    f_sid: str = ""
    push_id: str = _DEFAULT_PUSH_ID
    client_pctx: str = _DEFAULT_CLIENT_PCTX
    upload_url: str = _DEFAULT_UPLOAD_URL
    authenticated: bool = False
    _filepath: Path | None = None

    def __post_init__(self) -> None:
        if not self.authenticated and self.cookies:
            self.authenticated = any(k in self.cookies for k in _AUTH_COOKIE_KEYS)

    @property
    def valid(self) -> bool:
        return True

    @property
    def expired(self) -> bool:
        return False

    @property
    def account_name(self) -> str:
        return self.email

    def clone(self) -> "GeminiWebCredential":
        return GeminiWebCredential(
            email=self.email,
            cookies=dict(self.cookies),
            at_token=self.at_token,
            build_label=self.build_label,
            f_sid=self.f_sid,
            push_id=self.push_id,
            client_pctx=self.client_pctx,
            upload_url=self.upload_url,
            authenticated=self.authenticated,
            _filepath=self._filepath,
        )


Cred = GeminiWebCredential


def parse_cookies(cookies_input: Union[str, Dict[str, str], None]) -> Dict[str, str]:
    """Parse a raw HTTP `Cookie` header string or normalize a cookie dict."""
    if not cookies_input:
        return {}
    if isinstance(cookies_input, dict):
        return {str(k): str(v) for k, v in cookies_input.items()}
    if isinstance(cookies_input, str):
        cookies: dict[str, str] = {}
        for item in cookies_input.split(";"):
            item = item.strip()
            if not item or "=" not in item:
                continue
            key, val = item.split("=", 1)
            cookies[key.strip()] = val.strip()
        return cookies
    return {}


def _cred_path(email: str, creds_dir: Path | None = None) -> Path:
    base = creds_dir or CREDS_DIR
    return base / f"{email}.json"


def save(cred: GeminiWebCredential, creds_dir: Path | None = None) -> Path:
    """Save Gemini Web cookie credentials to `agent_lib/.credentials/gemini_web/<email>.json`."""
    base = creds_dir or CREDS_DIR
    base.mkdir(parents=True, exist_ok=True)
    target = _cred_path(cred.email, base)
    data = {
        "email": cred.email,
        "cookies": cred.cookies,
        "at_token": cred.at_token,
        "build_label": cred.build_label,
    }
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    cred._filepath = target
    return target


def load(
    email_or_path: Optional[Union[str, Path]] = None,
    creds_dir: Path | None = None,
) -> list[GeminiWebCredential]:
    """Load saved cookie credentials from `creds_dir` (default: `agent_lib/.credentials/gemini_web`)."""
    base = creds_dir or CREDS_DIR
    paths: list[Path] = []
    if email_or_path:
        candidate = Path(email_or_path)
        if candidate.is_file():
            paths = [candidate]
        elif base.exists():
            raw_str = str(email_or_path)
            stem = raw_str[:-5] if raw_str.endswith(".json") else raw_str
            direct = _cred_path(stem, base)
            if direct.is_file():
                paths = [direct]
            else:
                low = stem.lower()
                paths = [p for p in sorted(base.glob("*.json")) if low in p.stem.lower()]
    elif base.exists():
        paths = sorted(base.glob("*.json"))

    creds: list[GeminiWebCredential] = []
    for p in paths:
        if not p.is_file():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            creds.append(
                GeminiWebCredential(
                    email=raw.get("email", p.stem),
                    cookies=parse_cookies(raw.get("cookies", {})),
                    at_token=raw.get("at_token", "") or "",
                    build_label=raw.get("build_label") or _DEFAULT_BUILD,
                    _filepath=p,
                )
            )
        except Exception:
            pass
    return creds


def make_http_session(cred: Optional[GeminiWebCredential] = None) -> requests.Session:
    """Create a configured requests.Session with Gemini Web origin and cookie state."""
    sess = requests.Session()
    sess.headers.update(
        {
            "User-Agent": _DEFAULT_UA,
            "Referer": f"{_BASE_URL}/",
            "Origin": _BASE_URL,
            "X-Same-Domain": "1",
        }
    )
    if cred and cred.cookies:
        for name, value in cred.cookies.items():
            sess.cookies.set(name, value, domain=".google.com")
    return sess


def extract_wiz_data(html: str) -> dict:
    """Extract `window.WIZ_global_data` JSON (with regex fallbacks) from `/app` HTML."""
    m = _WIZ_RE.search(html)
    if m:
        try:
            data = json.loads(m.group(1))
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    out: dict[str, str] = {}
    for key, pattern in (
        ("SNlM0e", _SNLM0E_RE),
        ("cfb2h", _CFB2H_RE),
        ("FdrFJe", _FDRFJE_RE),
    ):
        found = pattern.search(html)
        if found:
            out[key] = found.group(1)
    return out


def bootstrap_session(
    sess: requests.Session,
    cred: Optional[GeminiWebCredential] = None,
    timeout: float | tuple[float, float] = (10.0, 20.0),
) -> dict:
    """Fetch `gemini.google.com/app` to populate session cookies and live page parameters.

    For zero-credential usage, initializes anonymous `NID`/`COMPASS` cookies so
    multi-turn conversations and `push.clients6.google.com/upload/` work natively.
    """
    resp = sess.get(f"{_BASE_URL}/app", timeout=timeout)
    resp.raise_for_status()
    wiz = extract_wiz_data(resp.text)

    if cred is not None:
        if wiz.get("cfb2h"):
            cred.build_label = wiz["cfb2h"]
        if wiz.get("FdrFJe"):
            cred.f_sid = str(wiz["FdrFJe"])
        if wiz.get("SNlM0e"):
            cred.at_token = wiz["SNlM0e"]
        if wiz.get("qKIAYe"):
            cred.push_id = wiz["qKIAYe"]
        if wiz.get("Ylro7b"):
            cred.client_pctx = wiz["Ylro7b"]
        if wiz.get("h1eoVe"):
            cred.upload_url = wiz["h1eoVe"]

    return wiz


def login() -> None:
    """Optional interactive cookie setup (not needed for default anonymous usage)."""
    print("=" * 60)
    print("Gemini Web Cookie Setup (Optional)")
    print("Note: Default Agent() works anonymously without credentials.")
    print("Cookies are only required for 4 Neon, 4 Carbon, or generate_image().")
    print("=" * 60)
    email = input("\nLabel / email (e.g. user@gmail.com): ").strip() or "user"
    raw_cookies = input("Paste Cookie header from gemini.google.com (DevTools -> Network): ").strip()
    parsed = parse_cookies(raw_cookies)
    if not parsed:
        print("\nNo valid cookies parsed; nothing saved.")
        return
    cred = GeminiWebCredential(email=email, cookies=parsed)
    sess = make_http_session(cred)
    try:
        bootstrap_session(sess, cred)
    except Exception as exc:
        print(f"Warning: live bootstrap verification failed ({exc}); saving cookies anyway.")
    out = save(cred)
    print(f"\nSaved Gemini Web credentials to: {out} (authenticated={cred.authenticated})")


if __name__ == "__main__":
    try:
        login()
    except KeyboardInterrupt:
        print("\nExiting...")
