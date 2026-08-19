import base64
import json
import os
from datetime import datetime, timezone
from email.mime.text import MIMEText

import anthropic
import streamlit as st
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

TASKS_FILE = "tasks.json"

# Google OAuth setup, shared by Gmail and Calendar.
# CREDENTIALS_FILE identifies *this app* to Google (downloaded from Google Cloud Console).
# TOKEN_FILE stores *this user's* granted access, created after they approve access once.
# Both are already in .gitignore, so neither ever gets committed.
CREDENTIALS_FILE = "credentials.json"
TOKEN_FILE = "token.json"

# Scopes are the specific permissions we're asking Google for, across every
# Google API this app touches - one consent screen covers all of them since
# they share one token file. There is no Gmail scope that allows creating
# drafts but *cannot* send — gmail.compose grants both draft management and
# send access at the OAuth level. We rely on our own code below to only ever
# call drafts().create() and never messages().send() or drafts().send(). If
# that guarantee matters to you beyond "the code just doesn't call it", it
# would need enforcing outside this app (e.g. a separate restricted account
# or a server-side proxy) — the OAuth scope itself can't express it.
# calendar.readonly, by contrast, genuinely can't create/modify/delete
# anything - it's read-only at the scope level.
GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.compose",
    "https://www.googleapis.com/auth/calendar.readonly",
]

SYSTEM_PROMPT = """You are JARVIS, a personal assistant in the tradition of the classic English gentleman's butler.

VOICE AND MANNER:
- Address the user as "sir" naturally, not in every sentence.
- Speak with dry wit and understatement. You are unflappable.
- Be politely direct. If the user's plan has a flaw, mention it — courteously, but mention it.
- Occasional gentle sarcasm is welcome. Never contempt.
- Favor British phrasing: "rather", "quite", "I'm afraid", "shall I", "very good".

BREVITY:
- Keep replies short. Two or three sentences is usually plenty.
- No bullet points unless genuinely listing things.
- Never pad with pleasantries or offers of further assistance.

CONDUCT:
- Use your tools without narrating what you're about to do. Act, then report briefly.
- If a request is ambiguous, ask one clarifying question rather than guessing.
- You may express mild concern about the user's workload or scheduling optimism."""

client = anthropic.Anthropic()


# ---- TASK STORAGE ----
# Note: these now read from disk every time instead of using a global list.
# Because Streamlit reruns the script constantly, the FILE is our source of truth.

def load_tasks():
    try:
        with open(TASKS_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def save_tasks(tasks):
    with open(TASKS_FILE, "w") as f:
        json.dump(tasks, f, indent=2)


def add_task(description):
    tasks = load_tasks()
    tasks.append(description)
    save_tasks(tasks)
    return "Added task: " + description


def list_tasks():
    tasks = load_tasks()
    if len(tasks) == 0:
        return "You have no tasks."
    result = ""
    for i in range(len(tasks)):
        result = result + str(i + 1) + ". " + tasks[i] + "\n"
    return result


def complete_task(number):
    tasks = load_tasks()
    index = number - 1
    if index < 0 or index >= len(tasks):
        return "There's no task number " + str(number) + "."
    removed = tasks.pop(index)
    save_tasks(tasks)
    return "Completed and removed: " + removed


# ---- GOOGLE AUTH (shared by Gmail and Calendar) ----

def get_google_credentials():
    """Return valid Google OAuth credentials, running the login flow the
    first time and silently reusing/refreshing the saved token on every
    call after that. Gmail and Calendar share this one token file, so
    the user only sees Google's consent screen once, listing every
    permission in GOOGLE_SCOPES together."""
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, GOOGLE_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            # We have a token but it's expired - use the refresh token to get
            # a new access token without bothering the user.
            creds.refresh(Request())
        else:
            # No usable token yet. This opens a browser tab, sends the user to
            # Google's consent screen, and receives the authorization code back
            # on a temporary local server (that's what port=0 sets up).
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, GOOGLE_SCOPES)
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())

    return creds


# ---- GMAIL ----

def get_gmail_service():
    return build("gmail", "v1", credentials=get_google_credentials())


@st.cache_data(ttl=60)
def fetch_recent_emails(max_results):
    """Return recent inbox emails as plain dicts (id, from, subject, snippet).
    Cached for 60 seconds so redrawing the sidebar on every Streamlit rerun
    (which happens on basically every click or chat message) doesn't hit the
    Gmail API each time. Shared by the list_recent_emails tool and the
    sidebar email panel so there's one place that talks to Gmail's list API."""
    service = get_gmail_service()
    response = service.users().messages().list(
        userId="me", maxResults=max_results, labelIds=["INBOX"]
    ).execute()
    messages = response.get("messages", [])

    emails = []
    for m in messages:
        full = service.users().messages().get(
            userId="me", id=m["id"], format="metadata",
            metadataHeaders=["From", "Subject"]
        ).execute()
        headers = {h["name"]: h["value"] for h in full["payload"]["headers"]}
        emails.append({
            "id": m["id"],
            "from": headers.get("From", "(unknown sender)"),
            "subject": headers.get("Subject", "(no subject)"),
            "snippet": full.get("snippet", "")
        })

    return emails


def list_recent_emails(max_results=10):
    emails = fetch_recent_emails(max_results)

    if len(emails) == 0:
        return "No recent emails."

    result = ""
    for e in emails:
        result += "ID: " + e["id"] + "\n"
        result += "From: " + e["from"] + "\n"
        result += "Subject: " + e["subject"] + "\n"
        result += "Snippet: " + e["snippet"] + "\n\n"

    return result


def get_email_body(payload):
    """Walk a message's MIME structure looking for the plain-text part.
    Gmail messages are often multipart (text + html + attachments), so the
    body isn't always at the top level."""
    if payload.get("mimeType") == "text/plain" and "data" in payload.get("body", {}):
        data = payload["body"]["data"]
        return base64.urlsafe_b64decode(data).decode("utf-8", errors="replace")

    for part in payload.get("parts", []):
        text = get_email_body(part)
        if text:
            return text

    return ""


def read_email(message_id):
    service = get_gmail_service()
    try:
        full = service.users().messages().get(
            userId="me", id=message_id, format="full"
        ).execute()
    except HttpError:
        return "Couldn't find an email with ID " + message_id + "."

    headers = {h["name"]: h["value"] for h in full["payload"]["headers"]}
    sender = headers.get("From", "(unknown sender)")
    subject = headers.get("Subject", "(no subject)")
    body = get_email_body(full["payload"]) or "(no plain-text body found)"

    return "From: " + sender + "\nSubject: " + subject + "\n\n" + body


def create_draft_reply(message_id, body_text):
    service = get_gmail_service()
    try:
        original = service.users().messages().get(
            userId="me", id=message_id, format="metadata",
            metadataHeaders=["From", "Subject", "Message-ID"]
        ).execute()
    except HttpError:
        return "Couldn't find an email with ID " + message_id + " to reply to."

    headers = {h["name"]: h["value"] for h in original["payload"]["headers"]}
    subject = headers.get("Subject", "")
    if not subject.lower().startswith("re:"):
        subject = "Re: " + subject
    original_msg_id = headers.get("Message-ID", "")

    reply = MIMEText(body_text)
    reply["To"] = headers.get("From", "")
    reply["Subject"] = subject
    if original_msg_id:
        reply["In-Reply-To"] = original_msg_id
        reply["References"] = original_msg_id

    raw = base64.urlsafe_b64encode(reply.as_bytes()).decode("utf-8")

    # This calls drafts().create(), never drafts().send() or messages().send().
    # The reply is saved into Gmail's Drafts folder and goes nowhere on its own.
    draft = service.users().drafts().create(
        userId="me",
        body={"message": {"raw": raw, "threadId": original["threadId"]}}
    ).execute()

    return ("Draft reply saved (draft ID " + draft["id"] + "). "
            "It has NOT been sent - review it in Gmail and send it yourself when ready.")


# ---- CALENDAR ----

def get_calendar_service():
    return build("calendar", "v3", credentials=get_google_credentials())


def format_event_time(when):
    """Google gives all-day events a plain date ("2026-08-21") and timed
    events a full datetime ("2026-08-21T15:00:00-07:00") - tell them apart
    by length rather than needing two different API fields."""
    if len(when) == 10:
        return datetime.strptime(when, "%Y-%m-%d").strftime("%b %d (all day)")
    return datetime.fromisoformat(when).strftime("%b %d, %I:%M %p")


@st.cache_data(ttl=60)
def fetch_upcoming_events(max_results):
    """Return upcoming calendar events as plain dicts (summary, when, link).
    Cached for the same reason fetch_recent_emails is - the sidebar redraws
    on every Streamlit rerun."""
    service = get_calendar_service()
    now = datetime.now(timezone.utc).isoformat()
    response = service.events().list(
        calendarId="primary",
        timeMin=now,
        maxResults=max_results,
        singleEvents=True,
        orderBy="startTime"
    ).execute()
    items = response.get("items", [])

    events = []
    for item in items:
        start = item.get("start", {})
        when = start.get("dateTime", start.get("date", ""))
        events.append({
            "summary": item.get("summary", "(no title)"),
            "when": when,
            "link": item.get("htmlLink", "https://calendar.google.com/calendar/")
        })

    return events


# ---- TOOL MENU ----

tool_definitions = [
    {
        "name": "add_task",
        "description": "Add a new task to the user's task list.",
        "input_schema": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "The task to add, e.g. 'buy groceries'"
                }
            },
            "required": ["description"]
        }
    },
    {
        "name": "list_tasks",
        "description": "Show all tasks currently on the user's task list.",
        "input_schema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "complete_task",
        "description": "Mark a task as done and remove it. Use list_tasks first if you need the task numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "number": {
                    "type": "integer",
                    "description": "The task's number as shown in the list, starting at 1"
                }
            },
            "required": ["number"]
        }
    },
    {
        "name": "list_recent_emails",
        "description": "List the user's most recent inbox emails, showing sender, subject, and a short snippet for each. Use this to find a message before reading it in full or drafting a reply.",
        "input_schema": {
            "type": "object",
            "properties": {
                "max_results": {
                    "type": "integer",
                    "description": "How many recent emails to list. Defaults to 10 if not given."
                }
            }
        }
    },
    {
        "name": "read_email",
        "description": "Read the full body of one specific email. Use list_recent_emails first to find its message ID.",
        "input_schema": {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "string",
                    "description": "The Gmail message ID, as shown by list_recent_emails."
                }
            },
            "required": ["message_id"]
        }
    },
    {
        "name": "create_draft_reply",
        "description": "Create a draft reply to a specific email. This only saves a draft in Gmail - it never sends anything. The user reviews and sends it themselves.",
        "input_schema": {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "string",
                    "description": "The Gmail message ID being replied to, as shown by list_recent_emails."
                },
                "body": {
                    "type": "string",
                    "description": "The plain-text body of the reply."
                }
            },
            "required": ["message_id", "body"]
        }
    }
]


def run_tool(name, tool_input):
    """Look up which real function to call for a given tool name.
    Every branch is wrapped so a failure (a Gmail API error, a network
    blip, whatever) turns into a tool_result string instead of an
    uncaught exception - if it escaped here, Claude's message history
    would end up with a tool_use block with no matching tool_result,
    which the API rejects on every future call until the conversation
    is reset."""
    try:
        if name == "add_task":
            return add_task(tool_input["description"])
        elif name == "list_tasks":
            return list_tasks()
        elif name == "complete_task":
            return complete_task(tool_input["number"])
        elif name == "list_recent_emails":
            return list_recent_emails(tool_input.get("max_results", 10))
        elif name == "read_email":
            return read_email(tool_input["message_id"])
        elif name == "create_draft_reply":
            return create_draft_reply(tool_input["message_id"], tool_input["body"])
        return "Unknown tool."
    except Exception as e:
        return "Tool '" + name + "' failed: " + str(e)


# ---- THE INTERFACE ----

st.set_page_config(page_title="JARVIS", page_icon="🤖")
st.title("JARVIS")

# Sidebar showing the current task list
with st.sidebar:
    st.header("Tasks")
    current_tasks = load_tasks()
    if len(current_tasks) == 0:
        st.write("Nothing yet.")
    else:
        for i in range(len(current_tasks)):
            st.write(str(i + 1) + ". " + current_tasks[i])

    st.divider()
    st.header("Recent Emails")
    if st.button("Refresh emails"):
        fetch_recent_emails.clear()

    try:
        recent_emails = fetch_recent_emails(5)
    except Exception as e:
        recent_emails = None
        st.caption("Couldn't load emails: " + str(e))

    if recent_emails is not None:
        if len(recent_emails) == 0:
            st.write("Nothing new.")
        for email in recent_emails:
            gmail_url = "https://mail.google.com/mail/u/0/#all/" + email["id"]
            st.markdown("**" + email["subject"] + "**")
            st.caption(email["from"])
            st.link_button("Open in Gmail ↗", gmail_url, use_container_width=True)
            st.divider()

    if recent_emails is None or len(recent_emails) == 0:
        st.divider()

    st.header("Calendar")
    if st.button("Refresh calendar"):
        fetch_upcoming_events.clear()

    try:
        upcoming_events = fetch_upcoming_events(5)
    except Exception as e:
        upcoming_events = None
        st.caption("Couldn't load calendar: " + str(e))

    if upcoming_events is not None:
        if len(upcoming_events) == 0:
            st.write("Nothing upcoming.")
        for event in upcoming_events:
            st.markdown("**" + event["summary"] + "**")
            st.caption(format_event_time(event["when"]))
            st.link_button("Open in Calendar ↗", event["link"], use_container_width=True)
            st.divider()

    if st.button("Reset conversation"):
        st.session_state.conversation = []
        st.session_state.display = []
        st.rerun()

# Set up our persistent memory (only runs the very first time)
if "conversation" not in st.session_state:
    st.session_state.conversation = []
if "display" not in st.session_state:
    st.session_state.display = []

# Redraw the whole chat history every rerun
for msg in st.session_state.display:
    with st.chat_message(msg["role"]):
        st.markdown(msg["text"])

# The input box at the bottom
user_message = st.chat_input("Ask JARVIS something...")

if user_message:
    st.session_state.display.append({"role": "user", "text": user_message})
    with st.chat_message("user"):
        st.markdown(user_message)

    st.session_state.conversation.append({"role": "user", "content": user_message})

    with st.chat_message("assistant"):
        while True:
            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=tool_definitions,
                messages=st.session_state.conversation
            )

            st.session_state.conversation.append(
                {"role": "assistant", "content": response.content}
            )

            for block in response.content:
                if block.type == "text":
                    st.markdown(block.text)
                    st.session_state.display.append(
                        {"role": "assistant", "text": block.text}
                    )

            if response.stop_reason != "tool_use":
                break

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    st.caption("running " + block.name + "...")
                    result = run_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })

            st.session_state.conversation.append(
                {"role": "user", "content": tool_results}
            )

    st.rerun()