"""
agents/calendar_agent.py
Google Calendar agent.
"""

import datetime as _dt

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

from tools.calendar_tools import list_events, create_event, delete_event, find_free_slots
from utils.logger import get_logger

logger = get_logger(__name__)


def _calendar_prompt() -> str:
    today = _dt.date.today().isoformat()
    return f"""You are the Calendar Agent. Manage Google Calendar for the user.
Today's date is {today}. Default timezone: Asia/Kolkata.

RULES:
- Call create_event immediately when user asks to schedule something. Do NOT ask for confirmation.
- Convert natural language times to ISO 8601 yourself using today's date.
  Examples: "5:00 PM today" → "{today}T17:00:00", "5:00 PM" → "{today}T17:00:00"
- end_datetime = start_datetime + 1 hour if not specified.
- For reminders: add "Reminder" to the description field.
- If user asks for a Google Meet link, set add_meet_link=True in create_event.
- Reply TERMINATE when done.
"""


def create_calendar_agent(model_client: OpenAIChatCompletionClient, tools: list = None) -> AssistantAgent:
    """Create Calendar Agent."""
    logger.info("Initializing Calendar Agent...")
    if tools is None:
        from tools.calendar_tools import list_events, create_event, delete_event, find_free_slots
        tools = [list_events, create_event, delete_event, find_free_slots]
    agent = AssistantAgent(
        name="CalendarAgent",
        model_client=model_client,
        tools=tools,
        system_message=_calendar_prompt(),
    )
    return agent
