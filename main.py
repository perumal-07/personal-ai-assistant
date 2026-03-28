"""
main.py
AutoGen Multi-Agent Assistant — Slack Socket Mode + FastAPI REST.

Socket Mode connects to Slack via WebSocket (no public URL / ngrok needed).
The FastAPI server runs on localhost for the /api/chat and health endpoints.
"""

import asyncio
import re
import sys
import threading
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

from slack_bolt import App
from slack_bolt.adapter.socket_mode.websocket_client import SocketModeHandler

from config.settings import (
    SLACK_BOT_TOKEN,
    SLACK_SIGNING_SECRET,
    SLACK_APP_TOKEN,
    HOST,
    PORT,
)
from agents.orchestrator import run_task
from utils.logger import get_logger
from utils.database import init_db, upsert_user, save_chat
from utils.google_auth import generate_auth_url, complete_auth

logger = get_logger(__name__)

# ── Validate tokens ──────────────────────────────────────────────────────────────
if not SLACK_BOT_TOKEN:
    logger.warning("SLACK_BOT_TOKEN is not set. Slack integration will be disabled.")
    bolt_app = None
else:
    # ── Slack Bolt App ───────────────────────────────────────────────────────────────
    bolt_app = App(
        token=SLACK_BOT_TOKEN,
        signing_secret=SLACK_SIGNING_SECRET,
        token_verification_enabled=False,  # skip auth.test on startup to avoid SSL issues
    )

if not SLACK_APP_TOKEN:
    logger.warning("SLACK_APP_TOKEN is not set. Socket Mode will be disabled.")
elif not SLACK_APP_TOKEN.startswith("xapp-"):
    logger.warning("SLACK_APP_TOKEN must start with 'xapp-'. Check your .env file.")
    SLACK_APP_TOKEN = None  # disable


# If no Slack token, create a dummy app to avoid decorator errors
if bolt_app is None:
    class DummyApp:
        def event(self, *args, **kwargs):
            def decorator(func):
                return func
            return decorator
        def command(self, *args, **kwargs):
            def decorator(func):
                return func
            return decorator
    bolt_app = DummyApp()


# ── Helper: strip bot mention tags from text ─────────────────────────────────────
def _clean_text(text: str) -> str:
    """Remove <@UXXXXXXX> mention tags and strip whitespace."""
    return re.sub(r"<@[A-Z0-9]+>", "", text or "").strip()


# ── Helper: post 'thinking' → run agent → update/post reply ─────────────────────
def _run_and_respond(client, channel: str, thread_ts, user_message: str, slack_user_id: str = "unknown"):
    """
    1. Post an immediate "thinking" placeholder to Slack.
    2. Run the agent task (in a new event loop since we're in a sync handler).
    3. Update the placeholder with the real response.
    """
    thinking_ts = None
    try:
        msg = client.chat_postMessage(
            channel=channel,
            thread_ts=thread_ts,
            text="⌛ _Thinking..._",
        )
        thinking_ts = msg["ts"]
    except Exception as e:
        logger.error(f"Could not post thinking message: {e}")

    # Run the async agent in a new event loop
    try:
        response_text = asyncio.run(run_task(user_message, slack_user_id))
        if not response_text:
            response_text = "I was unable to process that request. Please try again."
        # Include the user's query in the response for clarity
        response_text = f"Query: {user_message}\n\n{response_text}"

    except RuntimeError as e:
        if "GOOGLE_AUTH_REQUIRED" in str(e):
            try:
                auth_url = generate_auth_url(slack_user_id, channel, client)
                client.chat_postMessage(
                    channel=channel,
                    thread_ts=thread_ts,
                    text=f"🔐 Google login required. Click here to connect your account:\n{auth_url}"
                )
            except Exception as auth_err:
                logger.error(f"Failed to send auth URL: {auth_err}")
            return
        logger.error(f"Agent task failed: {e}")
        response_text = f"❌ Error: {str(e)}"
    except Exception as e:
        logger.error(f"Agent task failed: {e}")
        response_text = f"❌ Error: {str(e)}"

    # Save to DB
    try:
        save_chat(slack_user_id, channel, thread_ts or "", user_message, response_text)
    except Exception as e:
        logger.warning(f"DB save failed: {e}")

    # Post response, splitting into Slack-friendly chunks if necessary
    def _post_chunks(text: str):
        max_len = 3000
        chunks = [text[i : i + max_len] for i in range(0, len(text), max_len)]
        if thinking_ts:
            # update first chunk
            try:
                client.chat_update(channel=channel, ts=thinking_ts, text=chunks[0])
            except Exception as e:
                logger.error(f"Could not update thinking message: {e}")
                # fall back to posting
                client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=chunks[0])
        else:
            client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=chunks[0])
        # post remaining
        for extra in chunks[1:]:
            try:
                client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=extra)
            except Exception as e:
                logger.error(f"Failed to post additional chunk: {e}")

    try:
        _post_chunks(response_text)
    except Exception as e:
        logger.error(f"Could not post agent response: {e}")
        # last-resort single post
        try:
            client.chat_postMessage(channel=channel, thread_ts=thread_ts, text=response_text)
        except Exception:
            pass


# ── Event: @mention ──────────────────────────────────────────────────────────────
@bolt_app.event("app_mention")
def handle_mention(event, client, say):
    """Respond when the bot is @mentioned in any channel or thread."""
    raw_text = _clean_text(event.get("text", ""))
    channel = event["channel"]
    thread_ts = event.get("thread_ts") or event.get("ts")

    # Strip leading /ai prefix so @mention works like /ai in threads
    user_message = re.sub(r"^/ai\s*", "", raw_text, flags=re.IGNORECASE).strip()

    if not user_message:
        say(text="Hi! How can I help you? (Tip: In threads, just start your message with `ai ` or `@mention` me instead of `/ai`)", thread_ts=thread_ts)
        return

    slack_user_id = event.get("user", "unknown")
    try:
        user_info = client.users_info(user=slack_user_id)
        profile = user_info["user"]["profile"]
        name = profile.get("real_name") or profile.get("display_name", "")
        upsert_user(slack_user_id, name=name)
    except Exception as e:
        logger.warning(f"DB upsert failed: {e}")
    logger.info(f"@mention: {user_message[:80]}")
    _run_and_respond(client, channel, thread_ts, user_message, slack_user_id=slack_user_id)


# ── Event: Message ───────────────────────────────────────────────────────────────
@bolt_app.event("message")
def handle_message(event, client):
    """Respond to DMs, and any message starting with 'ai' or '/ai'."""
    channel = event.get("channel", "")
    channel_type = event.get("channel_type", "")
    
    # Skip bot messages, edits, deletes etc.
    if event.get("bot_id") or event.get("subtype"):
        return

    user_message = _clean_text(event.get("text", ""))
    if not user_message:
        return

    thread_ts = event.get("thread_ts") or event.get("ts")

    # 1. Process all Direct Messages
    if channel.startswith("D") or channel_type == "im":
        slack_user_id = event.get("user", "unknown")
        try:
            user_info = client.users_info(user=slack_user_id)
            profile = user_info["user"]["profile"]
            name = profile.get("real_name") or profile.get("display_name", "")
            upsert_user(slack_user_id, name=name)
        except Exception as e:
            logger.warning(f"DB upsert failed: {e}")
        logger.info(f"DM received: {user_message[:80]}")
        threading.Thread(target=_run_and_respond, args=(client, channel, thread_ts, user_message, slack_user_id), daemon=True).start()
        return

    # 2. Process messages that start with '/ai' or 'ai' (Solves 'Slash command in thread' error)
    # This acts as a fallback for threads, or allows users to remove the slash command completely.
    match = re.match(r"^(?:/?ai\s+)(.*)", user_message, flags=re.IGNORECASE)
    if match:
        question = match.group(1).strip()
        if not question:
            client.chat_postMessage(
                channel=channel,
                thread_ts=thread_ts,
                text="Usage: `ai <your question>`\n"
                     "💡 *Tip: This works in threads too! You can just start your message with `ai `*"
            )
            return
        slack_user_id = event.get("user", "unknown")
        try:
            user_info = client.users_info(user=slack_user_id)
            profile = user_info["user"]["profile"]
            name = profile.get("real_name") or profile.get("display_name", "")
            upsert_user(slack_user_id, name=name)
        except Exception as e:
            logger.warning(f"DB upsert failed: {e}")
        logger.info(f"Message matched 'ai' trigger: {question[:80]}")
        threading.Thread(target=_run_and_respond, args=(client, channel, thread_ts, question, slack_user_id), daemon=True).start()
        return


# ── Slash Command: /ai ───────────────────────────────────────────────────────────
@bolt_app.command("/ai")
def handle_ai_command(ack, command, client):
    """Handle /ai <your question> slash command — works in channels only (Slack limitation)."""
    ack()

    text = (command.get("text") or "").strip()
    channel_id = command.get("channel_id", "")

    if not text:
        client.chat_postMessage(
            channel=channel_id,
            text="Usage: `/ai <your question>`\nExamples:\n"
                 "• `/ai what is the weather in Salem?`\n"
                 "• `/ai send an email to john@example.com`\n"
                 "• `/ai what's on my calendar this week?`\n\n"
                 "💡 *In threads, just start your message with `ai ` or @mention me instead of using `/ai`*",
        )
        return

    logger.info(f"/ai command: {text[:80]}")
    threading.Thread(target=_run_and_respond, args=(client, channel_id, None, text), daemon=True).start()


# ── Shortcut: ask_ai (works in threads too) ──────────────────────────────────────
@bolt_app.shortcut("ask_ai")
def handle_ask_ai_shortcut(ack, shortcut, client):
    """Global shortcut — opens a modal so user can type their question from anywhere including threads."""
    ack()
    trigger_id = shortcut["trigger_id"]
    # Store channel + thread context in private_metadata
    channel = shortcut.get("channel", {}).get("id", "")
    thread_ts = shortcut.get("message", {}).get("thread_ts") or shortcut.get("message", {}).get("ts", "")

    client.views_open(
        trigger_id=trigger_id,
        view={
            "type": "modal",
            "callback_id": "ask_ai_modal",
            "private_metadata": f"{channel}|{thread_ts}",
            "title": {"type": "plain_text", "text": "Ask AI"},
            "submit": {"type": "plain_text", "text": "Ask"},
            "close": {"type": "plain_text", "text": "Cancel"},
            "blocks": [
                {
                    "type": "input",
                    "block_id": "question_block",
                    "label": {"type": "plain_text", "text": "Your question"},
                    "element": {
                        "type": "plain_text_input",
                        "action_id": "question_input",
                        "multiline": True,
                        "placeholder": {"type": "plain_text", "text": "What is the weather in Salem?"},
                    },
                }
            ],
        },
    )


# ── Modal submission: ask_ai_modal ───────────────────────────────────────────────
@bolt_app.view("ask_ai_modal")
def handle_ask_ai_modal(ack, body, client):
    """Handle modal submission — run agent and post reply in original channel/thread."""
    ack()
    text = body["view"]["state"]["values"]["question_block"]["question_input"]["value"].strip()
    metadata = body["view"].get("private_metadata", "|").split("|")
    channel = metadata[0] if metadata[0] else body["user"]["id"]
    thread_ts = metadata[1] if len(metadata) > 1 and metadata[1] else None

    if not text:
        return

    logger.info(f"ask_ai shortcut: {text[:80]}")
    threading.Thread(target=_run_and_respond, args=(client, channel, thread_ts, text), daemon=True).start()


# ── Slash Command: /weather ──────────────────────────────────────────────────────
@bolt_app.command("/weather")
def handle_weather_command(ack, command, client):
    """Handle /weather <city> slash command."""
    ack()
    city = (command.get("text") or "Salem").strip()
    channel_id = command.get("channel_id", "")
    logger.info(f"/weather command for: {city}")
    threading.Thread(
        target=_run_and_respond,
        args=(client, channel_id, None, f"What is the current weather in {city}?"),
        daemon=True,
    ).start()


# ── Slash Command: /email ────────────────────────────────────────────────────────
@bolt_app.command("/email")
def handle_email_command(ack, command, client):
    """Handle /email - lists inbox or auto-responds."""
    ack()
    text = (command.get("text") or "list my recent emails").strip()
    channel_id = command.get("channel_id", "")
    logger.info(f"/email command: {text[:80]}")
    threading.Thread(target=_run_and_respond, args=(client, channel_id, None, text), daemon=True).start()

def _start_socket_mode_with_retry(bolt_app, token, max_retries: int = 10):
    """Connect Socket Mode with exponential backoff retry on timeout/errors."""
    import time
    handler = SocketModeHandler(bolt_app, token)
    for attempt in range(1, max_retries + 1):
        try:
            handler.connect()
            logger.info("✅ Slack Socket Mode connected — no public URL needed!")
            return handler
        except Exception as e:
            wait = min(2 ** attempt, 60)  # exponential backoff, max 60s
            logger.warning(f"Socket Mode connect attempt {attempt} failed: {e}. Retrying in {wait}s...")
            time.sleep(wait)
    logger.error("❌ Socket Mode failed after all retries.")
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("AutoGen Multi-Agent Assistant starting up...")

    try:
        init_db()
    except Exception as e:
        logger.warning(f"DB init failed (continuing without DB): {e}")

    socket_handler = None
    if SLACK_APP_TOKEN and isinstance(bolt_app, App):
        socket_handler = await asyncio.get_event_loop().run_in_executor(
            None, _start_socket_mode_with_retry, bolt_app, SLACK_APP_TOKEN
        )
    else:
        logger.warning("Socket Mode not started — SLACK_APP_TOKEN missing or invalid, or Slack disabled.")

    app.state.socket_handler = socket_handler
    yield

    # Graceful shutdown
    if socket_handler:
        try:
            socket_handler.close()
        except Exception:
            pass
    logger.info("AutoGen Multi-Agent Assistant shutting down.")


app = FastAPI(
    title="AutoGen Multi-Agent Assistant",
    description="AI-powered personal assistant with Gmail, Calendar, Weather, and Web Search.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Google OAuth2 Callback ───────────────────────────────────────────────────────
@app.get("/oauth2callback", tags=["Auth"])
async def oauth2callback(request: Request):
    state = request.query_params.get("state", "")
    code = request.query_params.get("code", "")
    if not state or not code:
        raise HTTPException(status_code=400, detail="Missing state or code.")
    success = complete_auth(state, code)
    if not success:
        raise HTTPException(status_code=400, detail="Invalid or expired OAuth state.")
    return JSONResponse({"status": "ok", "message": "Google account connected! You can close this tab."})


# ── Health endpoints ─────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    return {"status": "ok", "service": "AutoGen Multi-Agent Assistant"}


@app.get("/health", tags=["Health"])
async def health(request: Request):
    handler = getattr(request.app.state, "socket_handler", None)
    return {
        "status": "healthy",
        "slack_bot_token": bool(SLACK_BOT_TOKEN),
        "slack_app_token": bool(SLACK_APP_TOKEN),
        "socket_mode_active": bool(handler),
        "signing_secret": bool(SLACK_SIGNING_SECRET),
    }


# ── Direct REST API (test without Slack) ─────────────────────────────────────────
@app.post("/api/chat", tags=["API"])
async def chat_api(request: Request):
    """
    Direct REST endpoint for testing without Slack.
    Body: {"message": "your question"}
    Returns: {"response": "agent answer"}
    """
    body = await request.json()
    user_message = (body.get("message") or "").strip()

    if not user_message:
        raise HTTPException(status_code=400, detail="'message' field is required.")

    response = await run_task(user_message)
    return JSONResponse({"response": response})


# ── Entry point ──────────────────────────────────────────────────────────────────
def _free_port(port: int):
    """Kill any process holding the given port so we can bind cleanly."""
    import socket as _socket

    # Quick check — if port is free already, nothing to do
    with _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", port)) != 0:
            return  # port is already free

    try:
        import psutil

        for conn in psutil.net_connections(kind="inet"):
            if conn.laddr.port == port and conn.status == "LISTEN":
                try:
                    proc = psutil.Process(conn.pid)
                    print(f"⚠️ Killing old process on port {port}: PID {conn.pid} ({proc.name()})")
                    proc.kill()
                except Exception:
                    pass
    except ImportError:
        # psutil not installed — fall back to OS-level approach
        import subprocess
        import sys

        if sys.platform == "win32":
            try:
                subprocess.check_output(
                    f"for /f \"tokens=5\" %a in ('netstat -aon ^| findstr :{port}') "
                    "do taskkill /F /PID %a",
                    shell=True,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass

    import time as _time

    _time.sleep(1)  # give the OS a moment to release the port


if __name__ == "__main__":
    _free_port(int(PORT))

    print("\n🚀 AutoGen Multi-Agent Assistant")
    print(f"📡 REST API: http://{HOST}:{PORT}")
    print("🔌 Slack: Socket Mode (no public URL needed)")
    print("✅ Starting...\n")

    uvicorn.run(
        "main:app",
        host=HOST,
        port=int(PORT),
        reload=False,
        log_level="info",
    )
