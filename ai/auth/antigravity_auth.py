"""
Antigravity Authentication Setup
================================
Run this script to authenticate with your Google Account and generate the
credentials file needed for the Antigravity Agent.
"""

import json
import datetime
import os
import urllib.parse
import webbrowser
import requests
from http.server import HTTPServer, BaseHTTPRequestHandler
from threading import Thread
from typing import Optional

# ============================================================================
# Configuration
# ============================================================================

CLIENT_ID = "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com"
CLIENT_SECRET = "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"
REDIRECT_URI = "http://localhost:65200/oauth-callback"
REDIRECT_PORT = 65200

AUTH_URL = "https://accounts.google.com/o/oauth2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"

SCOPES = [
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/cclog",
    "https://www.googleapis.com/auth/experimentsandconfigs",
]

# Output file path (current directory)
TOKEN_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "credentials.json")


# ============================================================================
# OAuth Callback Handler
# ============================================================================

class OAuthCallbackHandler(BaseHTTPRequestHandler):
    """HTTP handler to capture OAuth callback."""

    auth_code: Optional[str] = None
    error: Optional[str] = None

    def log_message(self, format: str, *args) -> None:
        """Suppress logs."""
        pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)

        if "code" in params:
            OAuthCallbackHandler.auth_code = params["code"][0]
            self._send_success_response()
        elif "error" in params:
            OAuthCallbackHandler.error = params.get("error_description", params["error"])[0]
            self._send_error_response(OAuthCallbackHandler.error)
        else:
            self._send_error_response("No authorization code received")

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
    """Authenticate with Google OAuth via browser."""
    print("\nOpening browser for Google login...")
    print("Please check your browser window.")

    # Build authorization URL
    auth_params = {
        "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent",
    }
    auth_url = f"{AUTH_URL}?{urllib.parse.urlencode(auth_params)}"

    # Start local server
    OAuthCallbackHandler.auth_code = None
    OAuthCallbackHandler.error = None

    server = HTTPServer(("localhost", REDIRECT_PORT), OAuthCallbackHandler)
    server_thread = Thread(target=server.handle_request)
    server_thread.start()

    webbrowser.open(auth_url)

    print("Waiting for authentication callback...")
    try:
        server_thread.join(timeout=300)
    except KeyboardInterrupt:
        server.shutdown()
        print("\nFlow interrupted by user.")
        return

    server.server_close()

    if OAuthCallbackHandler.error:
        print(f"\n✗ Authentication failed: {OAuthCallbackHandler.error}")
        return

    if not OAuthCallbackHandler.auth_code:
        print("\n✗ Authentication timed out.")
        return

    print("\nAuthorization code received. Exchanging for tokens...")
    exchange_code(OAuthCallbackHandler.auth_code)


def exchange_code(code: str):
    """Exchange authorization code for tokens and save to file."""
    try:
        response = requests.post(TOKEN_URL, data={
            "client_id": CLIENT_ID,
            "client_secret": CLIENT_SECRET,
            "code": code,
            "redirect_uri": REDIRECT_URI,
            "grant_type": "authorization_code",
        })

        if response.status_code == 200:
            data = response.json()
            access_token = data["access_token"]

            # 1. Fetch User Email for Filename
            print("Fetching user info...")
            user_info = requests.get(
                "https://www.googleapis.com/oauth2/v2/userinfo",
                headers={"Authorization": f"Bearer {access_token}"}
            )

            if user_info.status_code == 200:
                email = user_info.json().get("email", "unknown_user")
            else:
                email = "user_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                print(f"Warning: Could not fetch email ({user_info.status_code}). Using timestamp.")

            # Calculate expiry
            expires_in = data.get("expires_in", 3600)
            expiry_timestamp = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=expires_in)

            # Prepare token data
            token_data = {
                "email": email, # Store email inside too for reference
                "access_token": access_token,
                "refresh_token": data.get("refresh_token"),
                "expiry_date": int(expiry_timestamp.timestamp() * 1000),
            }

            # 2. Determine Output Path
            # Save to: ../.credentials/antigravity/{email}.json
            root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            creds_dir = os.path.join(root_dir, ".credentials", "antigravity")
            os.makedirs(creds_dir, exist_ok=True)

            filename = f"{email}.json"
            save_path = os.path.join(creds_dir, filename)

            # Save to file
            with open(save_path, "w") as f:
                json.dump(token_data, f, indent=2)

            print(f"\n✓ SUCCESS! Credentials saved to:")
            print(f"  {save_path}")
            print(f"  (Account: {email})")
        else:
            print(f"\n✗ Token exchange failed: {response.text}")

    except Exception as e:
        print(f"\n✗ Error during token exchange: {e}")


if __name__ == "__main__":
    try:
        login()
    except KeyboardInterrupt:
        print("\nExiting...")