"""
tools/gmail_tools.py
Gmail API tool functions used by the Email Agent.
"""

import base64
import re
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import markdown

from utils.google_auth import get_gmail_service
from utils.logger import get_logger

logger = get_logger(__name__)


def list_emails(max_results: int = 3, query: str = "", slack_user_id: str = "default") -> str:
    service = get_gmail_service(slack_user_id)
    try:
        result = service.users().messages().list(userId="me", maxResults=max_results, q=query).execute()
        messages = result.get("messages", [])
        
        if not messages:
            return "No unread emails found."
        
        output = f"Found {len(messages)} unread email(s):\n\n"
        for i, msg in enumerate(messages, 1):
            msg_detail = service.users().messages().get(
                userId="me", id=msg["id"], format="full"
            ).execute()
            headers = {h["name"]: h["value"] for h in msg_detail["payload"]["headers"]}
            snippet = msg_detail.get("snippet", "")[:80]
            body = _extract_body(msg_detail["payload"])
            
            output += f"{i}. **ID:** {msg['id']}\n"
            output += f"   **From:** {headers.get('From', 'Unknown')}\n"
            output += f"   **Subject:** {headers.get('Subject', '(no subject)')}\n"
            output += f"   **Date:** {headers.get('Date', 'Unknown')}\n"
            output += f"   **Preview:** {snippet}...\n"
            output += f"   **Body:**\n{body}\n\n"
        
        logger.info(f"Fetched {len(messages)} emails.")
        return output.strip()
    
    except RuntimeError:
        raise
    except Exception as e:
        logger.error(f"Error listing emails: {e}")
        return f"Error fetching emails: {str(e)}"


def _sanitize_message_id(message_id: str) -> str:
    """Strip whitespace and angle-bracket wrappers that make Gmail IDs invalid."""
    return message_id.strip().strip("<>").strip()


def read_email(message_id: str, slack_user_id: str = "default") -> dict:
    message_id = _sanitize_message_id(message_id)
    if not message_id:
        return {"error": "Invalid message ID: empty after sanitization."}
    service = get_gmail_service(slack_user_id)
    try:
        msg = service.users().messages().get(userId="me", id=message_id, format="full").execute()

        headers = {h["name"]: h["value"] for h in msg["payload"]["headers"]}
        body = _extract_body(msg["payload"])

        return {
            "id": message_id,
            "subject": headers.get("Subject", "(no subject)"),
            "from": headers.get("From", ""),
            "date": headers.get("Date", ""),
            "body": body,
        }

    except RuntimeError:
        raise
    except Exception as e:
        logger.error(f"Error reading email {message_id}: {e}")
        return {"error": str(e)}


def send_email(to: str, subject: str, body: str, slack_user_id: str = "default") -> str:
    service = get_gmail_service(slack_user_id)
    try:
        # Validate inputs
        if not to or '@' not in to:
            return "❌ Invalid recipient email address."
        if not subject:
            return "❌ Email subject cannot be empty."
        if not body:
            return "❌ Email body cannot be empty."

        # Convert escaped newline sequences into real newlines.
        body = re.sub(r'\\r\\n', '\n', body)
        body = re.sub(r'\\n', '\n', body)

        # Append professional signature
        signature = (
            "\n\n---\n"
            "**Best regards,**\n\n"
            "Team Coders"
        )
        full_body = body.strip() + signature

        # Convert markdown text to HTML
        html_content = markdown.markdown(full_body, extensions=['extra', 'nl2br'])
        
        # Wrap in basic HTML for email clients
        html_body = f"""
        <html>
          <head>
            <style>
              body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333333; }}
              p {{ margin-bottom: 1em; }}
            </style>
          </head>
          <body>
            {html_content}
          </body>
        </html>
        """

        # Create a multipart message to support both plain text and HTML
        message = MIMEMultipart("alternative")
        message["to"] = to
        message["subject"] = subject

        # Attach the plain text (original markdown) and HTML versions
        part1 = MIMEText(full_body, "plain", "utf-8")
        part2 = MIMEText(html_body, "html", "utf-8")
        message.attach(part1)
        message.attach(part2)

        # Send via Gmail API
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        sent = service.users().messages().send(userId="me", body={"raw": raw}).execute()

        logger.info(f"Email sent to {to}, message ID: {sent['id']}")
        return f"✅ Email sent successfully to {to} with subject '{subject}'.\n\n**Email Content (Preview):**\n{full_body}"

    except RuntimeError:
        raise
    except Exception as e:
        import traceback
        logger.error(f"Error sending email: {e}\n{traceback.format_exc()}")
        return f"❌ Failed to send email: {str(e)}"


def reply_to_email(message_id: str, body: str, slack_user_id: str = "default") -> str:
    service = get_gmail_service(slack_user_id)
    try:
        if not message_id:
            return "❌ Invalid message ID."
        if not body:
            return "❌ Email body cannot be empty."
            
        # Get the original email metadata
        orig_msg = service.users().messages().get(
            userId="me", 
            id=message_id, 
            format="metadata", 
            metadataHeaders=["To", "From", "Subject", "Message-ID", "References"]
        ).execute()
        
        headers = {h["name"]: h["value"] for h in orig_msg["payload"]["headers"]}
        
        orig_from = headers.get("From", "")
        orig_subject = headers.get("Subject", "")
        orig_msg_id = headers.get("Message-ID", "")
        orig_references = headers.get("References", "")
        
        if not orig_from:
            return "❌ Could not determine original sender to reply to."
            
        # Ensure subject starts with Re:
        if not orig_subject.lower().startswith("re:"):
            subject = f"Re: {orig_subject}"
        else:
            subject = orig_subject
            
        to = orig_from
            
        # Convert escaped newline sequences into real newlines.
        body = re.sub(r'\\r\\n', '\n', body)
        body = re.sub(r'\\n', '\n', body)

        # Append professional signature
        signature = (
            "\n\n---\n"
            "**Best regards,**\n\n"
            "Team Coders"
        )
        full_body = body.strip() + signature

        # Convert markdown text to HTML
        html_content = markdown.markdown(full_body, extensions=['extra', 'nl2br'])
        
        # Wrap in basic HTML for email clients
        html_body = f"""
        <html>
          <head>
            <style>
              body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333333; }}
              p {{ margin-bottom: 1em; }}
            </style>
          </head>
          <body>
            {html_content}
          </body>
        </html>
        """

        # Create a multipart message to support both plain text and HTML
        message = MIMEMultipart("alternative")
        message["to"] = to
        message["subject"] = subject
        
        # Add headers to ensure it threads properly as a reply
        if orig_msg_id:
            message["In-Reply-To"] = orig_msg_id
            if orig_references:
                message["References"] = f"{orig_references} {orig_msg_id}"
            else:
                message["References"] = orig_msg_id

        # Attach the plain text (original markdown) and HTML versions
        part1 = MIMEText(full_body, "plain", "utf-8")
        part2 = MIMEText(html_body, "html", "utf-8")
        message.attach(part1)
        message.attach(part2)

        # Send via Gmail API as a reply thread
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        sent = service.users().messages().send(
            userId="me", 
            body={"raw": raw, "threadId": orig_msg.get("threadId")}
        ).execute()

        logger.info(f"Replied to {to}, thread ID: {sent.get('threadId')}")
        return f"✅ Reply sent successfully to {to} with subject '{subject}'.\n\n**Email Content (Preview):**\n{full_body}"

    except RuntimeError:
        raise
    except Exception as e:
        import traceback
        logger.error(f"Error replying to email: {e}\n{traceback.format_exc()}")
        return f"❌ Failed to reply to email: {str(e)}"



def search_emails(query: str, max_results: int = 10, slack_user_id: str = "default") -> str:
    return list_emails(max_results=max_results, query=query, slack_user_id=slack_user_id)


def _extract_body(payload: dict) -> str:
    """Recursively extract plain text body from a Gmail message payload."""
    if payload.get("mimeType") == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")

    for part in payload.get("parts", []):
        result = _extract_body(part)
        if result:
            return result

    return ""
