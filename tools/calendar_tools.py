"""
tools/calendar_tools.py
Google Calendar API tool functions used by the Calendar Agent.
"""

from datetime import datetime, timedelta
from typing import Optional
import pytz

from utils.google_auth import get_calendar_service
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_TIMEZONE = "Asia/Kolkata"


def list_events(
    days_ahead: int = 7, max_results: int = 10, timezone: str = DEFAULT_TIMEZONE, slack_user_id: str = "default"
) -> str:
    service = get_calendar_service(slack_user_id)
    try:
        tz = pytz.timezone(timezone)
        now = datetime.now(tz)
        time_min = now.isoformat()
        try:
            days = int(days_ahead)
        except (ValueError, TypeError):
            # LLM passed a date string instead of int — compute difference from today
            days = (datetime.strptime(str(days_ahead), "%Y-%m-%d").date() - now.date()).days
            days = max(days, 1)
        time_max = (now + timedelta(days=days)).isoformat()

        events_result = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=time_min,
                timeMax=time_max,
                maxResults=max_results,
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )

        events = events_result.get("items", [])
        formatted = []

        for event in events:
            start = event["start"].get("dateTime", event["start"].get("date", ""))
            end = event["end"].get("dateTime", event["end"].get("date", ""))
            formatted.append(
                {
                    "id": event["id"],
                    "summary": event.get("summary", "(no title)"),
                    "start": start,
                    "end": end,
                    "location": event.get("location", ""),
                    "description": event.get("description", ""),
                    "attendees": [a["email"] for a in event.get("attendees", [])],
                }
            )

        logger.info(f"Fetched {len(formatted)} calendar events.")
        if not formatted:
            return "No events found."

        lines = []
        for e in formatted:
            lines.append(
                f"- {e['summary']} | {e['start']} → {e['end']}"
                + (f" | {e['location']}" if e['location'] else "")
            )
        return "\n".join(lines)

    except Exception as e:
        logger.error(f"Error listing events: {e}")
        return f"Error listing events: {e}"


def create_event(
    summary: str,
    start_datetime: str,
    end_datetime: str,
    description: str = "",
    location: str = "",
    attendees: Optional[list[str]] = None,
    timezone: str = DEFAULT_TIMEZONE,
    add_meet_link: bool = False,
    slack_user_id: str = "default",
) -> dict:
    service = get_calendar_service(slack_user_id)
    try:
        try:
            datetime.fromisoformat(start_datetime)
            datetime.fromisoformat(end_datetime)
        except ValueError as ve:
            logger.error(f"Invalid ISO datetime provided: {ve}")
            return {"error": f"invalid datetime format: {ve}"}

        event_body = {
            "summary": summary,
            "description": description,
            "location": location,
            "start": {"dateTime": start_datetime, "timeZone": timezone},
            "end": {"dateTime": end_datetime, "timeZone": timezone},
        }

        if add_meet_link:
            import uuid
            event_body["conferenceData"] = {
                "createRequest": {
                    "requestId": uuid.uuid4().hex,
                    "conferenceSolutionKey": {"type": "hangoutsMeet"},
                }
            }

        if attendees:
            event_body["attendees"] = [{"email": email} for email in attendees]

        event = service.events().insert(
            calendarId="primary",
            body=event_body,
            conferenceDataVersion=1 if add_meet_link else 0,
        ).execute()

        meet_link = (
            event.get("conferenceData", {}).get("entryPoints", [{}])[0].get("uri", "")
        )

        logger.info(f"Event created: {event.get('htmlLink')}")
        result = {
            "status": "created",
            "id": event["id"],
            "summary": event.get("summary"),
            "start": event["start"].get("dateTime"),
            "end": event["end"].get("dateTime"),
            "link": event.get("htmlLink"),
        }
        if meet_link:
            result["meet_link"] = meet_link
        return result

    except Exception as e:
        body_info = locals().get("event_body")
        if body_info is not None:
            logger.error(f"Error creating event: {e} | body={body_info}")
        else:
            logger.error(f"Error creating event: {e}")
        return {"error": str(e)}


def delete_event(event_id: str, slack_user_id: str = "default") -> dict:
    service = get_calendar_service(slack_user_id)
    try:
        service.events().delete(calendarId="primary", eventId=event_id).execute()
        logger.info(f"Event {event_id} deleted.")
        return {"status": "deleted", "event_id": event_id}

    except Exception as e:
        logger.error(f"Error deleting event {event_id}: {e}")
        return {"error": str(e)}


def find_free_slots(
    date: str,
    duration_minutes: int = 60,
    timezone: str = DEFAULT_TIMEZONE,
    slack_user_id: str = "default",
) -> list[dict]:
    service = get_calendar_service(slack_user_id)
    try:
        tz = pytz.timezone(timezone)
        day_start = tz.localize(datetime.strptime(f"{date} 08:00", "%Y-%m-%d %H:%M"))
        day_end = tz.localize(datetime.strptime(f"{date} 18:00", "%Y-%m-%d %H:%M"))

        body = {
            "timeMin": day_start.isoformat(),
            "timeMax": day_end.isoformat(),
            "items": [{"id": "primary"}],
            "timeZone": timezone,
        }

        freebusy = service.freebusy().query(body=body).execute()
        busy_times = freebusy["calendars"]["primary"]["busy"]

        busy_intervals = [
            (
                datetime.fromisoformat(b["start"]).astimezone(tz),
                datetime.fromisoformat(b["end"]).astimezone(tz),
            )
            for b in busy_times
        ]

        duration_minutes = int(duration_minutes)
        free_slots = []
        current = day_start

        for busy_start, busy_end in sorted(busy_intervals):
            if current + timedelta(minutes=duration_minutes) <= busy_start:
                free_slots.append(
                    {
                        "start": current.isoformat(),
                        "end": busy_start.isoformat(),
                    }
                )
            current = max(current, busy_end)

        if current + timedelta(minutes=duration_minutes) <= day_end:
            free_slots.append(
                {
                    "start": current.isoformat(),
                    "end": day_end.isoformat(),
                }
            )

        return free_slots

    except Exception as e:
        logger.error(f"Error finding free slots: {e}")
        return [{"error": str(e)}]
