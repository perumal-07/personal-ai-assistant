"""
utils/google_auth.py
Handles Google OAuth2 authentication and service client creation.
Per-user token support: each Slack user gets their own token file.
"""

import json
import os
import threading

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build

from config.settings import GOOGLE_CREDENTIALS_PATH, GOOGLE_TOKEN_PATH, GOOGLE_SCOPES, GOOGLE_REDIRECT_URI

# Pending OAuth flows: state ->(flow, slack_user_id, slack_channel, slack_client)
_pending_flows: dict = {}
_pending_lock = threading.Lock()


def _token_path(slack_user_id: str) -> str:
    """Return per-user token file path."""
    base = os.path.dirname(GOOGLE_TOKEN_PATH)
    return os.path.join(base, f"token_{slack_user_id}.json")


def get_google_credentials(slack_user_id: str = "default") -> Credentials:
    """
    Load Google OAuth2 credentials for a specific Slack user.
    Raises RuntimeError("GOOGLE_AUTH_REQUIRED") if token missing/invalid.
    """
    token_file = _token_path(slack_user_id)

    creds = None
    if os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, GOOGLE_SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            with open(token_file, "w") as f:
                f.write(creds.to_json())
            return creds
        except Exception:
            pass

    raise RuntimeError("GOOGLE_AUTH_REQUIRED")


def generate_auth_url(slack_user_id: str, slack_channel: str, slack_client) -> str:
    """Generate a Google OAuth URL for a specific Slack user."""
    flow = Flow.from_client_secrets_file(
        GOOGLE_CREDENTIALS_PATH,
        scopes=GOOGLE_SCOPES,
        redirect_uri=GOOGLE_REDIRECT_URI,
    )
    auth_url, state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    with _pending_lock:
        _pending_flows[state] = (flow, slack_user_id, slack_channel, slack_client)
    return auth_url


def complete_auth(state: str, code: str) -> bool:
    """Complete OAuth flow — saves per-user token and notifies Slack user."""
    with _pending_lock:
        entry = _pending_flows.pop(state, None)
    if not entry:
        return False

    flow, slack_user_id, slack_channel, slack_client = entry
    flow.fetch_token(code=code)
    creds = flow.credentials

    token_file = _token_path(slack_user_id)
    with open(token_file, "w") as f:
        f.write(creds.to_json())

    try:
        slack_client.chat_postMessage(
            channel=slack_channel,
            text="✅ Google account connected successfully! You can now use Gmail and Calendar."
        )
    except Exception:
        pass

    return True


def get_gmail_service(slack_user_id: str = "default"):
    """Return an authenticated Gmail API service client for a specific user."""
    creds = get_google_credentials(slack_user_id)
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def get_calendar_service(slack_user_id: str = "default"):
    """Return an authenticated Google Calendar API service client for a specific user."""
    creds = get_google_credentials(slack_user_id)
    return build("calendar", "v3", credentials=creds, cache_discovery=False)
