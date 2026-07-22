"""
Codex Authentication Setup
===========================
Run this script to authenticate with your OpenAI account and generate the
credentials file needed for the Codex Agent.

Uses the same OAuth PKCE flow as the official Codex CLI.
"""

import json
import os
import sys
import base64
import hashlib
import secrets
import webbrowser
import urllib.parse
import requests
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import datetime, timezone
from typing import Optional

# ============================================================================
# Configuration
# ============================================================================

CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
AUTH_URL = "https://auth.openai.com/oauth/authorize"
TOKEN_URL = "https://auth.openai.com/oauth/token"
REDIRECT_URI = "http://localhost:1455/auth/callback"
REDIRECT_PORT = 1455

SCOPES = "openid email profile offline_access"


# ============================================================================
# PKCE Helpers
# ============================================================================

def generate_pkce_codes():
    """Generate PKCE code verifier and code challenge (S256)."""
    verifier_bytes = secrets.token_bytes(96)
    code_verifier = base64.urlsafe_b64encode(verifier_bytes).rstrip(b"=").decode("ascii")

    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")

    return code_verifier, code_challenge


def generate_state():
    """Generate a random state parameter for CSRF protection."""
    return secrets.token_urlsafe(32)


def parse_jwt_claims(token: str) -> dict:
    """Parse JWT claims without verifying signature."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return {}
        payload = parts[1]
        padding = 4 - len(payload) % 4
        if padding != 4:
            payload += "=" * padding
        decoded = base64.urlsafe_b64decode(payload)
        return json.loads(decoded)
    except Exception:
        return {}


# ============================================================================
# OAuth Callback Handler
# ============================================================================

class OAuthCallbackHandler(BaseHTTPRequestHandler):
    """HTTP handler to capture OAuth callback from OpenAI."""

    auth_code: Optional[str] = None
    auth_state: Optional[str] = None
    error: Optional[str] = None

    def log_message(self, format: str, *args) -> None:
        """Suppress logs."""
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/auth/callback":
            params = urllib.parse.parse_qs(parsed.query)

            if "error" in params:
                OAuthCallbackHandler.error = params.get("error_description", params["error"])[0]
                self._send_error_response(OAuthCallbackHandler.error)
                return

            code = params.get("code", [None])[0]
            state = params.get("state", [None])[0]

            if not code or not state:
                OAuthCallbackHandler.error = "Missing code or state"
                self._send_error_response("Missing code or state in callback")
                return

            OAuthCallbackHandler.auth_code = code
            OAuthCallbackHandler.auth_state = state
            self._send_success_response()

        else:
            self.send_response(404)
            self.end_headers()

    def _send_success_response(self):
        html = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Authentication Successful</title>
            <style>
                @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
                *, *::before, *::after { margin: 0; padding: 0; box-sizing: border-box; }
                body {
                    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                    display: flex; justify-content: center; align-items: center;
                    min-height: 100vh; background: #141414; color: #f5f5f5; overflow: hidden;
                }

                .container {
                    text-align: center; padding: 4rem 3.5rem; max-width: 520px; width: 92%;
                    animation: fadeUp 0.5s 0.1s cubic-bezier(0.16, 1, 0.3, 1) forwards; opacity: 0;
                }
                .icon-circle {
                    width: 96px; height: 96px; border-radius: 50%;
                    display: flex; align-items: center; justify-content: center;
                    margin: 0 auto 2.5rem; position: relative;
                    background: rgba(34, 197, 94, 0.12); border: 1.5px solid rgba(34, 197, 94, 0.28);
                    animation: popIn 0.5s 0.2s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
                    opacity: 0; transform: scale(0.5);
                }
                .icon-circle::before {
                    content: ''; position: absolute; inset: -8px; border-radius: 50%;
                    border: 2px solid rgba(34, 197, 94, 0.3);
                    animation: ringPulse 0.8s 0.5s ease-out forwards; opacity: 0;
                }
                .icon-circle svg {
                    width: 40px; height: 40px; color: #22c55e;
                    stroke-dasharray: 24; stroke-dashoffset: 24;
                    animation: drawCheck 0.4s 0.55s ease forwards;
                }
                h1 {
                    font-size: 1.75rem; font-weight: 700; margin-bottom: 0.75rem;
                    letter-spacing: -0.03em; color: #e2e2e2;
                    animation: fadeUp 0.4s 0.7s cubic-bezier(0.16, 1, 0.3, 1) forwards; opacity: 0;
                }
                p {
                    color: #b2b2b2; font-size: 1rem; font-weight: 400; line-height: 1.7;
                    animation: fadeUp 0.4s 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards; opacity: 0;
                }
                .divider {
                    width: 48px; height: 1px; background: rgba(113, 113, 122, 0.25);
                    margin: 1.75rem auto; animation: fadeUp 0.4s 0.9s ease forwards; opacity: 0;
                }
                .hint {
                    color: #888888; font-size: 0.875rem; font-weight: 500;
                    display: flex; align-items: center; justify-content: center; gap: 8px;
                    animation: fadeUp 0.4s 0.95s ease forwards; opacity: 0;
                }
                .hint svg { width: 17px; height: 17px; opacity: 0.7; flex-shrink: 0; }
                @keyframes fadeUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }
                @keyframes popIn { from { opacity: 0; transform: scale(0.5); } to { opacity: 1; transform: scale(1); } }
                @keyframes ringPulse { 0% { opacity: 0.6; inset: -6px; } 100% { opacity: 0; inset: -24px; } }
                @keyframes drawCheck { to { stroke-dashoffset: 0; } }
            </style>
        </head>
        <body>
            <div class="container">
                <div class="icon-circle">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <polyline points="4 12 9 17 20 6"></polyline>
                    </svg>
                </div>
                <h1>Authentication Successful</h1>
                <p>You're all set. You can safely close this window.</p>
                <div class="divider"></div>
                <div class="hint">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="2" y="4" width="20" height="16" rx="2"></rect>
                        <path d="M7 15h0"></path>
                        <path d="M2 9h20"></path>
                    </svg>
                    Return to your terminal to continue
                </div>
            </div>
        </body>
        </html>
        """
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(html.encode())

    def _send_error_response(self, error: str):
        html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Authentication Failed</title>
            <style>
                @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
                *, *::before, *::after {{ margin: 0; padding: 0; box-sizing: border-box; }}
                body {{
                    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                    display: flex; justify-content: center; align-items: center;
                    min-height: 100vh; background: #141414; color: #f5f5f5; overflow: hidden;
                }}

                .container {{
                    text-align: center; padding: 4rem 3.5rem; max-width: 520px; width: 92%;
                    animation: fadeUp 0.5s 0.1s cubic-bezier(0.16, 1, 0.3, 1) forwards; opacity: 0;
                }}
                .icon-circle {{
                    width: 96px; height: 96px; border-radius: 50%;
                    display: flex; align-items: center; justify-content: center;
                    margin: 0 auto 2.5rem; position: relative;
                    background: rgba(239, 68, 68, 0.12); border: 1.5px solid rgba(239, 68, 68, 0.25);
                    animation: popIn 0.5s 0.2s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
                    opacity: 0; transform: scale(0.5);
                }}
                .icon-circle::before {{
                    content: ''; position: absolute; inset: -8px; border-radius: 50%;
                    border: 2px solid rgba(239, 68, 68, 0.25);
                    animation: ringPulse 0.8s 0.5s ease-out forwards; opacity: 0;
                }}
                .icon-circle svg {{
                    width: 40px; height: 40px; color: #f87171;
                    stroke-dasharray: 34; stroke-dashoffset: 34;
                    animation: drawX 0.4s 0.55s ease forwards;
                }}
                h1 {{
                    font-size: 1.75rem; font-weight: 700; margin-bottom: 0.75rem;
                    letter-spacing: -0.03em; color: #e2e2e2;
                    animation: fadeUp 0.4s 0.7s cubic-bezier(0.16, 1, 0.3, 1) forwards; opacity: 0;
                }}
                p {{
                    color: #b2b2b2; font-size: 1rem; font-weight: 400; line-height: 1.7;
                    animation: fadeUp 0.4s 0.8s cubic-bezier(0.16, 1, 0.3, 1) forwards; opacity: 0;
                }}
                .error-message {{
                    font-family: 'SF Mono', Monaco, 'Cascadia Code', monospace;
                    background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.2);
                    padding: 10px 16px; border-radius: 8px; font-size: 0.875rem; color: #fca5a5;
                    margin-top: 1.25rem; display: inline-block; max-width: 100%; word-break: break-word;
                    animation: fadeUp 0.4s 0.9s ease forwards; opacity: 0; line-height: 1.6;
                }}
                .divider {{
                    width: 48px; height: 1px; background: rgba(113, 113, 122, 0.25);
                    margin: 1.75rem auto; animation: fadeUp 0.4s 1s ease forwards; opacity: 0;
                }}
                .hint {{
                    color: #888888; font-size: 0.875rem; font-weight: 500;
                    display: flex; align-items: center; justify-content: center; gap: 8px;
                    animation: fadeUp 0.4s 1.05s ease forwards; opacity: 0;
                }}
                .hint svg {{ width: 17px; height: 17px; opacity: 0.7; flex-shrink: 0; }}
                @keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(12px); }} to {{ opacity: 1; transform: translateY(0); }} }}
                @keyframes popIn {{ from {{ opacity: 0; transform: scale(0.5); }} to {{ opacity: 1; transform: scale(1); }} }}
                @keyframes ringPulse {{ 0% {{ opacity: 0.6; inset: -6px; }} 100% {{ opacity: 0; inset: -24px; }} }}
                @keyframes drawX {{ to {{ stroke-dashoffset: 0; }} }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="icon-circle">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                        <line x1="18" y1="6" x2="6" y2="18"></line>
                        <line x1="6" y1="6" x2="18" y2="18"></line>
                    </svg>
                </div>
                <h1>Authentication Failed</h1>
                <p>Something went wrong during the sign-in process.</p>
                <div class="error-message">{error}</div>
                <div class="divider"></div>
                <div class="hint">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="2" y="4" width="20" height="16" rx="2"></rect>
                        <path d="M7 15h0"></path>
                        <path d="M2 9h20"></path>
                    </svg>
                    Check your terminal for details
                </div>
            </div>
        </body>
        </html>
        """
        self.send_response(400)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(html.encode())

# ============================================================================
# Main Logic
# ============================================================================

def login():
    """Authenticate with OpenAI OAuth via browser (PKCE flow)."""
    print("\nOpening browser for OpenAI login...")
    print("Please check your browser window.")

    # Generate PKCE codes
    code_verifier, code_challenge = generate_pkce_codes()
    state = generate_state()

    # Build authorization URL
    auth_params = {
        "client_id": CLIENT_ID,
        "response_type": "code",
        "redirect_uri": REDIRECT_URI,
        "scope": SCOPES,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "prompt": "login",
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
    }
    auth_url = f"{AUTH_URL}?{urllib.parse.urlencode(auth_params)}"

    # Start local server
    OAuthCallbackHandler.auth_code = None
    OAuthCallbackHandler.auth_state = None
    OAuthCallbackHandler.error = None

    server = HTTPServer(("127.0.0.1", REDIRECT_PORT), OAuthCallbackHandler)
    server.timeout = 300  # 5 minutes

    try:
        webbrowser.open(auth_url)
    except Exception:
        print(f"\nCould not open browser. Please visit this URL:\n{auth_url}\n")

    print("Waiting for authentication callback...")
    while OAuthCallbackHandler.auth_code is None and OAuthCallbackHandler.error is None:
        server.handle_request()

    server.server_close()

    if OAuthCallbackHandler.error:
        print(f"\n✗ Authentication failed: {OAuthCallbackHandler.error}")
        return

    # Verify state
    if OAuthCallbackHandler.auth_state != state:
        print("\n✗ State mismatch — possible CSRF attack!")
        return

    print("\nAuthorization code received. Exchanging for tokens...")
    exchange_code(OAuthCallbackHandler.auth_code, code_verifier)


def exchange_code(code: str, code_verifier: str):
    """Exchange authorization code for tokens and save to file."""
    try:
        response = requests.post(TOKEN_URL, data={
            "grant_type": "authorization_code",
            "client_id": CLIENT_ID,
            "code": code,
            "redirect_uri": REDIRECT_URI,
            "code_verifier": code_verifier,
        }, headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        }, timeout=30)

        if response.status_code == 200:
            data = response.json()

            # Parse JWT for user info
            id_token = data.get("id_token", "")
            claims = parse_jwt_claims(id_token)

            email = claims.get("email", "unknown_user")
            auth_info = claims.get("https://api.openai.com/auth", {})
            account_id = auth_info.get("chatgpt_account_id", "")
            plan_type = auth_info.get("chatgpt_plan_type", "")

            # Build credential storage
            token_data = {
                "type": "codex",
                "email": email,
                "access_token": data.get("access_token", ""),
                "refresh_token": data.get("refresh_token", ""),
                "id_token": id_token,
                "account_id": account_id,
                "plan_type": plan_type,
                "expires_in": data.get("expires_in", 3600),
                "last_refresh": datetime.now(timezone.utc).isoformat(),
            }

            # Save to: ../.credentials/codex/{email}.json
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            creds_dir = os.path.join(root_dir, ".credentials", "codex")
            os.makedirs(creds_dir, exist_ok=True)

            filename = f"{email}.json"
            save_path = os.path.join(creds_dir, filename)

            with open(save_path, "w") as f:
                json.dump(token_data, f, indent=2)

            print(f"\n✓ SUCCESS! Credentials saved to:")
            print(f"  {save_path}")
            print(f"  (Account: {email}, Plan: {plan_type or 'N/A'})")
        else:
            print(f"\n✗ Token exchange failed: {response.text}")

    except Exception as e:
        print(f"\n✗ Error during token exchange: {e}")


if __name__ == "__main__":
    try:
        login()
    except KeyboardInterrupt:
        print("\nExiting...")
