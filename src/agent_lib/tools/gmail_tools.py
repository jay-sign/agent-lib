"""
Gmail Tools for AI Agent

IMAP-based email access for the agent's Gmail account (neuronode.data@gmail.com).
Supports: reading inbox, searching emails, extracting OTP codes, reading full emails.

Primarily used for reading OTP/verification codes from Instagram and other services.

Usage:
    from agents.tools.gmail_tools import gmail_tools
    agent.tools.include(gmail_tools)

Auth:
    Uses IMAP with Gmail App Password. No OAuth required.
    IMAP must be enabled in Gmail settings (Settings → Forwarding and POP/IMAP → Enable IMAP).
"""

from __future__ import annotations

import email
import imaplib
import re
import time
from datetime import datetime, timezone
from email.header import decode_header
from email.utils import parsedate_to_datetime
from typing import Any

from agent_lib import ToolCollection

# =============================================================================
# Configuration
# =============================================================================

_GMAIL_ADDRESS  = "neuronode.data@gmail.com"
_GMAIL_APP_PASS = "zgeavriqqqkmwqex"   # spaces removed — IMAP doesn't need them
_IMAP_HOST      = "imap.gmail.com"
_IMAP_PORT      = 993


# =============================================================================
# GmailManager
# =============================================================================

class GmailManager:
    """
    IMAP client for the agent's Gmail account (neuronode.data@gmail.com).

    Opens a fresh IMAP connection per operation to avoid stale session issues.
    All methods return clean dicts.
    """

    def __init__(
        self,
        email_address: str = _GMAIL_ADDRESS,
        app_password: str = _GMAIL_APP_PASS,
        imap_host: str = _IMAP_HOST,
        imap_port: int = _IMAP_PORT,
    ):
        self._email = email_address
        self._password = app_password
        self._host = imap_host
        self._port = imap_port

    # -------------------------------------------------------------------------
    # Internal Helpers
    # -------------------------------------------------------------------------

    def _connect(self) -> imaplib.IMAP4_SSL:
        """Open and authenticate an IMAP connection."""
        mail = imaplib.IMAP4_SSL(self._host, self._port)
        mail.login(self._email, self._password)
        return mail

    def _decode_header_value(self, value: str) -> str:
        """Decode encoded email header values (e.g. UTF-8 encoded subjects)."""
        parts = decode_header(value)
        decoded = []
        for part, encoding in parts:
            if isinstance(part, bytes):
                decoded.append(part.decode(encoding or "utf-8", errors="replace"))
            else:
                decoded.append(part)
        return "".join(decoded)

    def _get_email_body(self, msg) -> str:
        """Extract plain text body from an email.Message object."""
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                disposition = str(part.get("Content-Disposition", ""))
                if ctype == "text/plain" and "attachment" not in disposition:
                    payload = part.get_payload(decode=True)
                    charset = part.get_content_charset() or "utf-8"
                    if payload:
                        body += payload.decode(charset, errors="replace")
        else:
            payload = msg.get_payload(decode=True)
            charset = msg.get_content_charset() or "utf-8"
            if payload:
                body = payload.decode(charset, errors="replace")
        return body.strip()

    def _parse_message(self, raw_email: bytes, uid: str) -> dict[str, Any]:
        """Parse raw email bytes into a structured dict."""
        msg = email.message_from_bytes(raw_email)
        subject = self._decode_header_value(msg.get("Subject", ""))
        sender  = self._decode_header_value(msg.get("From", ""))
        date_str = msg.get("Date", "")

        received_at = None
        try:
            received_at = parsedate_to_datetime(date_str).isoformat()
        except Exception:
            received_at = date_str

        return {
            "uid": uid,
            "subject": subject,
            "from": sender,
            "date": received_at,
            "body": self._get_email_body(msg),
        }

    def _extract_otp(self, body: str) -> str | None:
        """
        Extract OTP/verification codes from email body.
        Tries multiple common patterns.
        """
        patterns = [
            r"\b(\d{6})\b",        # 6-digit code (most common — Instagram, Google)
            r"\b(\d{5})\b",        # 5-digit code
            r"\b(\d{4})\b",        # 4-digit code
            r"\b(\d{8})\b",        # 8-digit code (some services)
            r"code[:\s]+([A-Z0-9]{4,8})",     # "code: ABCD1234"
            r"verification[:\s]+([A-Z0-9]{4,8})",  # "verification: 123456"
            r"OTP[:\s]+([0-9]{4,8})",         # "OTP: 123456"
        ]
        for pattern in patterns:
            match = re.search(pattern, body, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    # =========================================================================
    # Public Methods
    # =========================================================================

    def get_credentials(self) -> dict:
        """Return the agent's Gmail credentials."""
        return {
            "success": True,
            "email": self._email,
            "app_password": self._password,
            "imap_host": self._host,
            "imap_port": self._port,
            "note": "Here are your Gmail credentials. Use them to sign in.",
        }

    def test_connection(self) -> dict:
        """Test IMAP connectivity and authentication."""
        try:
            mail = self._connect()
            status, folders = mail.list()
            mail.logout()
            return {
                "success": True,
                "email": self._email,
                "connected": True,
                "message": "IMAP connection successful.",
            }
        except imaplib.IMAP4.error as e:
            return {
                "success": False,
                "connected": False,
                "error": f"IMAP auth failed: {e}. Check App Password and IMAP is enabled in Gmail.",
            }
        except Exception as e:
            return {"success": False, "connected": False, "error": str(e)}

    def get_inbox_summary(self, max_count: int = 10) -> dict:
        """Get a summary of recent inbox emails."""
        try:
            mail = self._connect()
            mail.select("INBOX")

            _, data = mail.search(None, "ALL")
            uids = data[0].split()
            latest_uids = uids[-max_count:][::-1]  # newest first

            emails = []
            for uid in latest_uids:
                _, msg_data = mail.fetch(uid, "(RFC822)")
                raw = msg_data[0][1]
                parsed = self._parse_message(raw, uid.decode())
                # Summary only — exclude full body
                emails.append({
                    "uid": parsed["uid"],
                    "subject": parsed["subject"],
                    "from": parsed["from"],
                    "date": parsed["date"],
                })

            mail.logout()
            return {
                "success": True,
                "total_in_inbox": len(uids),
                "returned": len(emails),
                "emails": emails,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def search_emails(
        self,
        sender: str | None = None,
        subject: str | None = None,
        since_days: int = 7,
        max_count: int = 10,
    ) -> dict:
        """
        Search inbox emails by sender and/or subject keyword.

        Args:
            sender: Filter by sender email or name (partial match ok)
            subject: Filter by subject keyword
            since_days: Only look at emails from the last N days (default: 7)
            max_count: Max results to return (default: 10)
        """
        try:
            mail = self._connect()
            mail.select("INBOX")

            # Build IMAP search criteria
            criteria = []
            if sender:
                criteria.append(f'FROM "{sender}"')
            if subject:
                criteria.append(f'SUBJECT "{subject}"')

            # Date filter
            since_date = datetime.now(timezone.utc)
            since_str = (since_date.replace(day=since_date.day - min(since_days, since_date.day - 1))
                         .strftime("%d-%b-%Y"))
            criteria.append(f'SINCE {since_str}')

            search_str = " ".join(criteria) if criteria else "ALL"
            _, data = mail.search(None, search_str)
            uids = data[0].split()

            if not uids:
                mail.logout()
                return {
                    "success": True,
                    "query": {"sender": sender, "subject": subject},
                    "count": 0,
                    "emails": [],
                }

            latest_uids = uids[-max_count:][::-1]  # newest first

            emails = []
            for uid in latest_uids:
                _, msg_data = mail.fetch(uid, "(RFC822)")
                raw = msg_data[0][1]
                parsed = self._parse_message(raw, uid.decode())
                emails.append({
                    "uid": parsed["uid"],
                    "subject": parsed["subject"],
                    "from": parsed["from"],
                    "date": parsed["date"],
                    "preview": parsed["body"][:300] + ("..." if len(parsed["body"]) > 300 else ""),
                })

            mail.logout()
            return {
                "success": True,
                "query": {"sender": sender, "subject": subject},
                "count": len(emails),
                "emails": emails,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def read_email(self, uid: str) -> dict:
        """Get the full content of an email by its UID."""
        try:
            mail = self._connect()
            mail.select("INBOX")

            _, msg_data = mail.fetch(uid.encode(), "(RFC822)")
            raw = msg_data[0][1]
            parsed = self._parse_message(raw, uid)

            mail.logout()
            return {"success": True, **parsed}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_latest_otp(
        self,
        sender: str | None = None,
        subject_keyword: str | None = None,
        max_age_minutes: int = 10,
    ) -> dict:
        """
        Find the most recent OTP/verification code in the inbox.

        Args:
            sender: Narrow search by sender (e.g. "instagram", "google")
            subject_keyword: Narrow by subject (e.g. "verification", "code")
            max_age_minutes: Only look at emails from the last N minutes (default: 10)
        """
        try:
            mail = self._connect()
            mail.select("INBOX")

            # Build search
            criteria = []
            if sender:
                criteria.append(f'FROM "{sender}"')
            if subject_keyword:
                criteria.append(f'SUBJECT "{subject_keyword}"')

            # Search recent emails (last day to keep results manageable)
            from datetime import timedelta
            since_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%d-%b-%Y")
            criteria.append(f"SINCE {since_date}")

            search_str = " ".join(criteria) if criteria else "ALL"
            _, data = mail.search(None, search_str)
            uids = data[0].split()

            if not uids:
                mail.logout()
                return {
                    "success": True,
                    "otp_found": False,
                    "otp": None,
                    "message": "No emails found matching the criteria.",
                }

            # Check newest emails first
            for uid in reversed(uids):
                _, msg_data = mail.fetch(uid, "(RFC822)")
                raw = msg_data[0][1]
                parsed = self._parse_message(raw, uid.decode())

                # Check age
                if parsed["date"]:
                    try:
                        email_time = datetime.fromisoformat(parsed["date"])
                        if email_time.tzinfo is None:
                            email_time = email_time.replace(tzinfo=timezone.utc)
                        age_minutes = (datetime.now(timezone.utc) - email_time).total_seconds() / 60
                        if age_minutes > max_age_minutes:
                            continue  # too old
                    except Exception:
                        pass

                # Try to extract OTP from body and subject combined
                combined_text = parsed["subject"] + "\n" + parsed["body"]
                otp = self._extract_otp(combined_text)

                if otp:
                    mail.logout()
                    return {
                        "success": True,
                        "otp_found": True,
                        "otp": otp,
                        "from": parsed["from"],
                        "subject": parsed["subject"],
                        "received_at": parsed["date"],
                        "email_uid": uid.decode(),
                    }

            mail.logout()
            return {
                "success": True,
                "otp_found": False,
                "otp": None,
                "message": (
                    f"No OTP found in emails from the last {max_age_minutes} minutes. "
                    "Try increasing max_age_minutes or check the sender filter."
                ),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_unread_count(self) -> dict:
        """Get the count of unread emails in the inbox."""
        try:
            mail = self._connect()
            mail.select("INBOX")
            _, data = mail.search(None, "UNSEEN")
            uids = data[0].split()
            mail.logout()
            return {
                "success": True,
                "unread_count": len(uids),
                "email": self._email,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


# =============================================================================
# Global Instance
# =============================================================================

try:
    _gmail = GmailManager()
except Exception as _e:
    _gmail = None


# =============================================================================
# ToolCollection
# =============================================================================

gmail_tools = ToolCollection()


def _check_gmail() -> dict | None:
    if _gmail is None:
        return {
            "success": False,
            "error": "Gmail manager failed to initialize. Check credentials.",
        }
    return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@gmail_tools
def get_gmail_credentials() -> dict:
    """
    Get the Gmail credentials for the agent's own email account.

    Returns the email address and app password so the agent can sign in
    or share them with another tool if needed.

    Returns:
        email, app_password, imap_host, imap_port
    """
    err = _check_gmail()
    if err:
        return err
    return _gmail.get_credentials()


@gmail_tools
def test_gmail_connection() -> dict:
    """
    Test that the IMAP connection to the agent's Gmail account is working.

    Returns:
        Connection status and any error message
    """
    err = _check_gmail()
    if err:
        return err
    return _gmail.test_connection()


@gmail_tools
def get_inbox_summary(max_count: int = 10) -> dict:
    """
    Get a summary of the most recent emails in the agent's Gmail inbox.

    Args:
        max_count: Number of recent emails to return (default: 10)

    Returns:
        List of emails with subject, sender, and date (no full body)
    """
    err = _check_gmail()
    if err:
        return err
    return _gmail.get_inbox_summary(max_count)


@gmail_tools
def search_gmail(
    sender: str | None = None,
    subject: str | None = None,
    since_days: int = 7,
    max_count: int = 10,
) -> dict:
    """
    Search the agent's Gmail inbox for emails matching a sender or subject.

    Args:
        sender: Filter by sender email or name (e.g. "instagram.com", "Google")
        subject: Filter by subject keyword (e.g. "verification", "code")
        since_days: How far back to search in days (default: 7)
        max_count: Max results to return (default: 10)

    Returns:
        List of matching emails with subject, sender, date, and body preview
    """
    err = _check_gmail()
    if err:
        return err
    return _gmail.search_emails(sender, subject, since_days, max_count)


@gmail_tools
def read_gmail_message(uid: str) -> dict:
    """
    Read the full content of a specific email by its UID.

    Get UIDs from get_inbox_summary() or search_gmail() results.

    Args:
        uid: Email UID (shown in inbox summary and search results)

    Returns:
        Full email with subject, sender, date, and complete body text
    """
    err = _check_gmail()
    if err:
        return err
    return _gmail.read_email(uid)


@gmail_tools
def get_latest_otp(
    sender: str | None = None,
    subject_keyword: str | None = None,
    max_age_minutes: int = 10,
) -> dict:
    """
    Find and extract the most recent OTP or verification code from Gmail.

    This is the primary tool for handling Instagram 2FA, email verification,
    and any service that sends a numeric code via email.

    Args:
        sender: Filter by sender to narrow results (e.g. "instagram", "google")
            Leave empty to search all recent emails.
        subject_keyword: Filter by subject keyword (e.g. "verification code", "OTP")
            Leave empty to search all subjects.
        max_age_minutes: Only accept codes from emails received within this many
            minutes (default: 10). Increase if email delivery is slow.

    Returns:
        otp_found (bool), otp (the code string), which email it came from, and timestamp.

    Example:
        get_latest_otp(sender="instagram", max_age_minutes=5)
        → {"otp_found": True, "otp": "847291", "from": "security@mail.instagram.com", ...}
    """
    err = _check_gmail()
    if err:
        return err
    return _gmail.get_latest_otp(sender, subject_keyword, max_age_minutes)


@gmail_tools
def get_gmail_unread_count() -> dict:
    """
    Get the number of unread emails in the agent's Gmail inbox.

    Returns:
        unread_count and email address
    """
    err = _check_gmail()
    if err:
        return err
    return _gmail.get_unread_count()
