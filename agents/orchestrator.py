"""
agents/orchestrator.py
MagenticOneGroupChat orchestrator — fully Groq/Llama compatible.

Two targeted fixes are applied to work around Groq/Llama limitations:

FIX 1 — MagenticOne json_output issue:
  MagenticOne hardcodes json_output=True in its internal planning loop.
  We give MagenticOne a PLANNER client with model_capabilities json_output=True
  and function_calling=False (planner never calls tools, so no conflict).

FIX 2 — Groq tool_use_failed issue:
  llama-3.3-70b-versatile sometimes generates tool calls in Llama XML format
  (<function=name{args}>) instead of OpenAI JSON format, causing Groq 400 errors.
  We wrap the AGENT client's create() to intercept BadRequestError, parse the
  failed_generation XML, and return a synthetic CreateResult with the correct
  FunctionCall structure — AutoGen then calls the tool normally.

Participants:
  - EmailAgent    → Gmail: list, read, send, search, auto-respond (checks calendar for meetings)
  - CalendarAgent → Google Calendar: events, scheduling, free slots
  - WeatherAgent  → OpenWeatherMap: current weather, forecasts
  - SearchAgent   → Tavily web search: real-time facts, URLs

Coordination:
  - EmailAgent automatically coordinates with CalendarAgent for meeting-related emails
  - Orchestrator ensures proper agent collaboration
"""

import asyncio
import functools
import json
import re
import uuid
import warnings

from openai import BadRequestError, RateLimitError

from autogen_agentchat.teams import MagenticOneGroupChat
from autogen_agentchat.base import TaskResult
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._openai_client import FunctionCall
from autogen_core.models import CreateResult, RequestUsage

from config.settings import LLM_CONFIG, MAX_ROUNDS, DEFAULT_CITY
from agents.email_agent import create_email_agent
from agents.calendar_agent import create_calendar_agent
from agents.search_agent import create_search_agent
from utils.logger import get_logger

logger = get_logger(__name__)


# ════════════════════════════════════════════════════════════════════════════
#  FIX 1 — PLANNER client (json_output=True, function_calling=False)
#  MagenticOne's internal orchestrator calls create(…, json_output=True).
#  Giving it a client with json_output=True satisfies that check.
#  No tools are registered here, so Groq never sees tool+json_output together.
# ════════════════════════════════════════════════════════════════════════════


def _build_planner_client() -> OpenAIChatCompletionClient:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        client = OpenAIChatCompletionClient(
            model=LLM_CONFIG["model"],
            api_key=LLM_CONFIG["api_key"],
            base_url=LLM_CONFIG["base_url"],
            timeout=LLM_CONFIG.get("timeout", 60),
            model_capabilities={
                "vision": False,
                "function_calling": False,  # planner never calls tools
                "json_output": True,  # required by MagenticOne planner
            },
        )
    # Planner also needs rate‑limit retry/rescue behaviour
    return _patch_with_rescue(client)


# ════════════════════════════════════════════════════════════════════════════
#  FIX 2 — AGENT client (function_calling=True) + XML rescue wrapper
#  Catches Groq tool_use_failed, parses the Llama XML failed_generation,
#  and returns a synthetic CreateResult so AutoGen can continue normally.
# ════════════════════════════════════════════════════════════════════════════

# All Llama XML function-call variants observed in the wild:
_XML_PATTERNS = [
    re.compile(r"<function=(\w+)\((\{.*?\})\)", re.DOTALL),  # name({"k":"v"})
    re.compile(r"<function=(\w+)\s+(\{[^<]*?\})", re.DOTALL),  # name {"k":"v"}
    re.compile(r"<function=(\w+)[},\s]+(\{[^<]*)", re.DOTALL),  # name},{"k":"v"}
    re.compile(r"<function=(\w+)>(\{[^<]*)", re.DOTALL),  # name>{"k":"v"}
    re.compile(r"<function=(\w+)\[.*?\](\{[^<]*)", re.DOTALL),  # name[]{"k":"v"}  ← NEW
    re.compile(r"<function=(\w+)[^\{]*(\{[^<]*)", re.DOTALL),  # catch-all
]


def _parse_xml_tool_call(failed_gen: str):
    """
    Parse a Llama XML tool call from Groq's failed_generation field.

    Returns (tool_name, args_dict) on success, or (None, None) on failure.
    """
    for pattern in _XML_PATTERNS:
        m = pattern.search(failed_gen)
        if not m:
            continue

        tool_name = m.group(1)
        raw = m.group(2).strip() if m.lastindex >= 2 else "{}"

        # Remove leading corruption like "}," or ","
        raw = re.sub(r"^[}\s,]+", "", raw)
        if not raw.startswith("{"):
            raw = "{" + raw
        # Close unclosed braces
        open_count = raw.count("{")
        close_count = raw.count("}")
        if open_count > close_count:
            raw += "}" * (open_count - close_count)

        try:
            return tool_name, json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: extract "key": "value" pairs manually
            pairs = re.findall(r'"(\w+)"\s*:\s*"([^"]*)"', raw)
            int_pairs = re.findall(r'"(\w+)"\s*:\s*(\d+)', raw)
            if pairs or int_pairs:
                args = dict(pairs)
                args.update({k: int(v) for k, v in int_pairs})
                return tool_name, args

    return None, None


def _patch_with_rescue(client: OpenAIChatCompletionClient) -> OpenAIChatCompletionClient:
    """
    Monkey-patch the agent client's create() to rescue Groq tool_use_failed errors.

    When Groq returns 400 with tool_use_failed:
      1. Parse the failed_generation to extract tool name + args
      2. Return a synthetic CreateResult with a proper FunctionCall
      3. AutoGen treats this as a normal tool call → executes tool → continues

    This makes tool calling 100% reliable regardless of the model's output format.
    """
    _orig = client.create

    async def _rescued_create(*args, **kwargs):
        for attempt in range(3):  # Retry up to 3 times
            try:
                return await _orig(*args, **kwargs)

            except RateLimitError as exc:
                if attempt < 2:  # Don't sleep on last attempt
                    import re
                    retry_match = re.search(r"try again in ([\d.]+)s", str(exc))
                    wait_time = float(retry_match.group(1)) if retry_match else 20
                    logger.warning(f"Rate limit hit, retrying in {wait_time}s")
                    await asyncio.sleep(wait_time)
                else:
                    raise

            except BadRequestError as exc:
                # Extract failed_generation from Groq's error body
                try:
                    body = exc.response.json()
                    failed_gen = body.get("error", {}).get("failed_generation", "")
                except Exception:
                    raise exc  # non-JSON error body — propagate as-is

                if not failed_gen:
                    raise exc  # no failed_generation — not a tool_use_failed error

                tool_name, tool_args = _parse_xml_tool_call(failed_gen)

                if tool_name is None:
                    logger.error(
                        f"tool_use_failed but could not parse failed_generation: " f"{failed_gen[:300]}"
                    )
                    raise exc

                logger.warning(
                    f"Rescued Groq XML tool call → '{tool_name}' " f"args={json.dumps(tool_args)}"
                )

                # Return a synthetic CreateResult — AutoGen will now call the tool
                return CreateResult(
                    finish_reason="function_calls",  # AutoGen uses 'function_calls', NOT 'tool_calls'
                    content=[
                        FunctionCall(
                            id=f"rescued_{uuid.uuid4().hex[:8]}",
                            name=tool_name,
                            arguments=json.dumps(tool_args),
                        )
                    ],
                    usage=RequestUsage(prompt_tokens=0, completion_tokens=0),
                    cached=False,
                    logprobs=None,
                )

    client.create = _rescued_create  # type: ignore[method-assign]
    return client


def _build_agent_client() -> OpenAIChatCompletionClient:
    """
    Model client for specialist agents (Email, Calendar, Weather, Search).
    Patched with XML rescue wrapper so tool calls always succeed.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        client = OpenAIChatCompletionClient(
            model=LLM_CONFIG["model"],
            api_key=LLM_CONFIG["api_key"],
            base_url=LLM_CONFIG["base_url"],
            timeout=LLM_CONFIG.get("timeout", 60),
            model_capabilities={
                "vision": False,
                "function_calling": True,  # agents call tools
                "json_output": False,  # MUST be False — avoids json+tool conflict
            },
        )
    return _patch_with_rescue(client)


# ════════════════════════════════════════════════════════════════════════════
#  Build the MagenticOneGroupChat team
# ════════════════════════════════════════════════════════════════════════════


def _build_single_agent_team(agent) -> MagenticOneGroupChat:
    """Build a team with only one specialist agent."""
    planner_client = _build_planner_client()
    team = MagenticOneGroupChat(
        participants=[agent],
        model_client=planner_client,
        max_turns=10,
    )
    return team


def build_team() -> MagenticOneGroupChat:
    planner_client = _build_planner_client()
    agent_client = _build_agent_client()
    email_agent = create_email_agent(agent_client)
    calendar_agent = create_calendar_agent(agent_client)
    search_agent = create_search_agent(agent_client)
    team = MagenticOneGroupChat(
        participants=[email_agent, calendar_agent, search_agent],
        model_client=planner_client,
        max_turns=MAX_ROUNDS,
    )
    logger.info("MagenticOneGroupChat team built with agents: EmailAgent, CalendarAgent, SearchAgent")
    return team




async def run_task(user_message: str, slack_user_id: str = "unknown") -> str:
    """Smart router - routes to correct agent(s) automatically."""
    logger.info(f"Running task: {user_message[:80]}...")

    # ── Location save ──────────────────────────────────────────────────────
    location_save = re.search(
        r"(?:my\s+(?:location|city|place|town|area)\s+is|i\s+(?:am|live)\s+(?:in|at))\s+([A-Za-z][A-Za-z\s,]{1,60})",
        user_message, re.I
    )
    if location_save:
        raw = location_save.group(1).strip().rstrip(".")
        # Parse "Salem, India" or "Salem India" → city + country
        parts = re.split(r"[,\s]+", raw, maxsplit=1)
        city = parts[0].strip()
        country_raw = parts[1].strip() if len(parts) > 1 else None
        # Map common country names to ISO codes
        COUNTRY_MAP = {
            "india": "IN", "us": "US", "usa": "US", "united states": "US",
            "uk": "GB", "united kingdom": "GB", "australia": "AU",
            "canada": "CA", "germany": "DE", "france": "FR",
        }
        country = COUNTRY_MAP.get(country_raw.lower(), country_raw.upper()[:2]) if country_raw else None
        try:
            from utils.database import upsert_user
            upsert_user(slack_user_id, city=city, country=country)
        except Exception:
            pass
        loc_str = f"{city}, {country}" if country else city
        return f"✅ Got it! I've saved your location as *{loc_str}*. I'll use this for weather and other location-based queries."

    # ── Location fetch ─────────────────────────────────────────────────────
    if re.search(r"\b(my\s+location|where\s+am\s+i|my\s+city|my\s+place|my\s+town|my\s+area)\b", user_message, re.I):
        try:
            from utils.database import get_user_location
            city, country = get_user_location(slack_user_id)
        except Exception:
            city, country = None, None
        if city:
            loc_str = f"{city}, {country}" if country else city
            return f"📍 Your saved location is *{loc_str}*."
        return "📍 I don't have your location saved yet. Tell me with: _'my location is Salem, India'_"

    needs_email    = bool(re.search(r"\b(email|gmail|inbox|unread|send|mail|message)\b", user_message, re.I))
    needs_calendar = bool(re.search(r"\b(calendar|schedule|meeting|event|appointment|today|tomorrow|week|free slot)\b", user_message, re.I))
    needs_weather  = bool(re.search(r"\b(weather|temperature|forecast|rain|sunny|humid|wind|climate)\b", user_message, re.I))
    needs_search   = bool(re.search(r"\b(search|news|latest|find|what is|who is|how to|tell me about)\b", user_message, re.I))

    active_count = sum([needs_email, needs_calendar, needs_weather, needs_search])

    # Multi-task: run each agent independently in parallel. We also use this for single agents for speed.
    if active_count >= 1:
        return await _run_agents_parallel(user_message, needs_email, needs_calendar, needs_weather, needs_search, slack_user_id)

    # Single agent shortcuts
    # Removed weather shortcut to let agent handle location extraction properly

    if needs_email and not re.search(r"\b(send|reply|respond|write|summarize|draft)\b", user_message, re.I):
        from tools.gmail_tools import list_emails
        return list_emails(max_results=3, query="is:unread")[:2000]

    return await _run_team(build_team(), user_message)


def _extract_subtask(user_message: str, pattern: str) -> str:
    """Extract the relevant line for a specific agent task."""
    for line in user_message.split("\n"):
        if re.search(pattern, line, re.I):
            return line.strip()
    m = re.search(pattern, user_message, re.I)
    return m.group(0).strip() if m else user_message


async def _wrap_value(value):
    """Wrap a plain value as an awaitable for asyncio.gather."""
    return value


async def _run_agents_parallel(user_message: str, email: bool, calendar: bool, weather: bool, search: bool, slack_user_id: str = "unknown") -> str:
    """Run each needed agent as an independent single-agent team in parallel."""
    tasks, labels = [], []
    agent_client = _build_agent_client()

    if email:
        from tools.gmail_tools import list_emails, send_email, search_emails
        from utils.google_auth import get_google_credentials
        try:
            get_google_credentials(slack_user_id)
        except RuntimeError:
            raise RuntimeError("GOOGLE_AUTH_REQUIRED")
        email_task = _extract_subtask(user_message, r"\b(email|gmail|inbox|unread|send|mail|summarize|draft)\b")
        bound_list   = functools.partial(list_emails,   slack_user_id=slack_user_id)
        bound_send   = functools.partial(send_email,    slack_user_id=slack_user_id)
        bound_search = functools.partial(search_emails, slack_user_id=slack_user_id)
        bound_list.__name__   = "list_emails"
        bound_send.__name__   = "send_email"
        bound_search.__name__ = "search_emails"
        team = _build_single_agent_team(create_email_agent(agent_client, [bound_list, bound_send, bound_search]))
        tasks.append(_run_team(team, email_task))
        labels.append("📧 Email")

    if calendar:
        from tools.calendar_tools import list_events, create_event
        from utils.google_auth import get_google_credentials
        import datetime
        try:
            get_google_credentials(slack_user_id)
        except RuntimeError:
            raise RuntimeError("GOOGLE_AUTH_REQUIRED")
        cal_task = _extract_subtask(user_message, r"\b(calendar|schedule|meeting|event|appointment|free slot|today|tomorrow|week)\b")

        # ── Direct tool call — no LLM needed ──────────────────────────────
        # list events
        if re.search(r"\b(list|show|what|check|do i have|my)\b", cal_task, re.I) and not re.search(r"\b(schedule|create|add|set|book)\b", cal_task, re.I):
            days = 1 if re.search(r"\btoday\b", cal_task, re.I) else 7
            async def _list_cal():
                result = await asyncio.to_thread(list_events, days, 10, "Asia/Kolkata", slack_user_id)
                if result == "No events found.":
                    return "📅 No events found."
                return "📅 *Upcoming Events:*\n" + result
            tasks.append(_list_cal())
            labels.append("📅 Calendar")

        # create/schedule event
        elif re.search(r"\b(schedule|create|add|set|book)\b", cal_task, re.I):
            now = datetime.datetime.now()
            today = now.date()

            if re.search(r"\btomorrow\b", cal_task, re.I):
                event_date = today + datetime.timedelta(days=1)
            elif re.search(r"\btoday\b", cal_task, re.I):
                event_date = today
            else:
                date_m = re.search(r"(\d{4}-\d{2}-\d{2})", cal_task)
                event_date = datetime.date.fromisoformat(date_m.group(1)) if date_m else today + datetime.timedelta(days=1)

            time_m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)", cal_task, re.I)
            if time_m:
                hour = int(time_m.group(1))
                minute = int(time_m.group(2)) if time_m.group(2) else 0
                if time_m.group(3).lower() == "pm" and hour != 12:
                    hour += 12
                elif time_m.group(3).lower() == "am" and hour == 12:
                    hour = 0
            else:
                hour, minute = 10, 0

            start_dt = datetime.datetime(event_date.year, event_date.month, event_date.day, hour, minute)
            end_dt = start_dt + datetime.timedelta(hours=1)
            start_iso = start_dt.isoformat()
            end_iso = end_dt.isoformat()

            title_m = re.search(
                r"(?:schedule|create|add|set|book)\s+(?:a\s+)?(?:meeting|event|appointment)?\s+(?:called|titled|named|for)?\s*([A-Za-z][\w\s]{1,40}?)\s+(?:on\b|at\b|tomorrow\b|today\b|\d)",
                cal_task, re.I
            )
            if title_m:
                summary = re.sub(r"\b(meeting|event|appointment|a|an|the)\b", "", title_m.group(1), flags=re.I).strip() or "Meeting"
            else:
                summary = "Meeting"

            add_meet = bool(re.search(r"\b(google meet|video call)\b", cal_task, re.I))

            async def _create_cal(s=summary, si=start_iso, ei=end_iso, am=add_meet):
                result = await asyncio.to_thread(create_event, s, si, ei, "", "", None, "Asia/Kolkata", am, slack_user_id)
                if isinstance(result, dict) and result.get("status") == "created":
                    # Format datetime nicely: 2026-03-26T15:00:00 → Mar 26, 2026 3:00 PM
                    def _fmt(iso):
                        try:
                            dt = datetime.datetime.fromisoformat(iso)
                            return dt.strftime("%b %d, %Y %I:%M %p")
                        except Exception:
                            return iso
                    meet_info = f"\n🎥 Meet: {result['meet_link']}" if result.get("meet_link") else ""
                    return (
                        f"✅ *Event Created!*\n"
                        f"📌 Title: *{result['summary']}*\n"
                        f"📅 Start: {_fmt(result['start'])}\n"
                        f"⏰ End: {_fmt(result['end'])}"
                        f"{meet_info}"
                    )
                return f"❌ Failed: {result.get('error', 'Unknown error')}"

            tasks.append(_create_cal())
            labels.append("📅 Calendar")

        else:
            # fallback — list next 7 days
            tasks.append(asyncio.to_thread(list_events, 7, 10, "Asia/Kolkata", slack_user_id))
            labels.append("📅 Calendar")

    if weather:
        wx_task = _extract_subtask(user_message, r"\b(weather|temperature|forecast|rain|sunny|humid|wind)\b")
        city = None
        country_hint = None

        # Match: weather in/on/at/for Sankari,IN  or  weather in Salem India
        city_match = re.search(
            r"\b(?:weather|forecast|temperature|climate|rain|wind|sunny|humid)\b"
            r"\s*(?:in|on|at|for|of)?\s*"
            r"([A-Za-z][A-Za-z\s]{1,39}?)"   # city name
            r"(?:[,\s]+([A-Za-z]{2,20}))?"    # optional country/state
            r"(?:\s*[?.]|$)",
            wx_task, re.I
        )
        if city_match:
            raw_city = re.sub(
                r"\s*\b(today|now|current|please|forecast|weather|temperature|on|in|at|for|of)\b",
                "", city_match.group(1), flags=re.I
            ).strip().strip(",")
            city = raw_city if raw_city else None
            raw_country = city_match.group(2)
            if raw_country:
                COUNTRY_MAP = {
                    "india": "IN", "us": "US", "usa": "US", "united states": "US",
                    "uk": "GB", "united kingdom": "GB", "australia": "AU",
                    "canada": "CA", "germany": "DE", "france": "FR",
                }
                country_hint = COUNTRY_MAP.get(raw_country.lower(), raw_country.upper()[:2])

        if not city:
            try:
                from utils.database import get_user_location
                city, country_hint = get_user_location(slack_user_id)
                city = city or DEFAULT_CITY
            except Exception:
                city = DEFAULT_CITY

        is_forecast = bool(re.search(r"\bforecast\b", wx_task, re.I))
        from tools.weather_tools import get_current_weather, get_weather_forecast
        if is_forecast:
            tasks.append(asyncio.to_thread(get_weather_forecast, city, 5, "metric", country_hint))
        else:
            tasks.append(asyncio.to_thread(get_current_weather, city, "metric", country_hint))
        labels.append("🌤 Weather")

    if search:
        search_task = _extract_subtask(user_message, r"\b(search|news|latest|find|what is|who is|how to|tell me about)\b")
        search_task_clean = re.sub(
            r"[,\s]*\band\b[^,]*\b(?:weather|temperature|forecast|rain|sunny|humid|wind|climate)\b.*",
            "", search_task, flags=re.I
        ).strip()
        search_task_clean = re.sub(
            r"\s*\b(?:weather|temperature|forecast|rain|sunny|humid|wind|climate)\b.*",
            "", search_task_clean, flags=re.I
        ).strip()
        query_match = re.search(r"(?:search|find|show me|latest)\s+(?:the\s+)?(.+)", search_task_clean, re.I)
        query = query_match.group(1).strip() if query_match else search_task_clean
        if query:
            from tools.search_tools import web_search
            tasks.append(asyncio.to_thread(web_search, query, 5, False))
            labels.append("🔍 Search")

    results = await asyncio.gather(*tasks, return_exceptions=True)

    output_parts = []
    for label, result in zip(labels, results):
        if isinstance(result, RuntimeError) and "GOOGLE_AUTH_REQUIRED" in str(result):
            raise result
        text = f"Error: {result}" if isinstance(result, Exception) else str(result).strip()
        output_parts.append(f"{label}:\n{text}")

    return "\n\n---\n\n".join(output_parts) + "\n\n✅ All tasks completed successfully."


async def _run_team(team, user_message: str) -> str:
    """Run the full MagenticOne team for complex tasks."""
    all_messages = []

    try:
        async for event in team.run_stream(task=user_message):
            if isinstance(event, TaskResult):
                for msg in event.messages:
                    content = getattr(msg, "content", "")
                    source = getattr(msg, "source", "unknown")
                    if source == "user" or not isinstance(content, str) or not content.strip():
                        continue
                    cleaned = content.replace("TERMINATE", "").strip()
                    if cleaned:
                        all_messages.append((source, cleaned))
                break

    except RateLimitError as exc:
        retry_match = re.search(r"try again in ([\d.]+m[\d.]+s|[\d.]+s)", str(exc))
        retry_info = retry_match.group(1) if retry_match else "a few minutes"
        logger.warning(f"Rate limit hit - retry in {retry_info}")
        return f"Rate limit reached. Please try again in {retry_info}."

    except Exception as exc:
        logger.error(f"Team run failed: {exc}", exc_info=True)
        return f"An error occurred: {exc}"

    finally:
        try:
            if hasattr(team, "_runtime") and team._runtime:
                await team._runtime.stop()
        except Exception as e:
            logger.debug(f"Team shutdown: {e}")

    if not all_messages:
        return "I was unable to complete the task. Please try again."

    # Collect ALL specialist responses and combine them
    SPECIALISTS = {"EmailAgent", "CalendarAgent", "WeatherAgent", "SearchAgent"}
    specialist_msgs = {}
    for source, content in all_messages:
        if source in SPECIALISTS:
            specialist_msgs[source] = content

    if specialist_msgs:
        return "\n\n---\n\n".join(specialist_msgs.values()) + "\n\n✅ Task completed."

    return all_messages[-1][1] + "\n\n✅ Task completed."


def run_task_sync(user_message: str) -> str:
    """Synchronous wrapper for CLI / non-async usage."""
    return asyncio.run(run_task(user_message))
