import json
import anthropic
import streamlit as st

TASKS_FILE = "tasks.json"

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
    }
]


def run_tool(name, tool_input):
    """Look up which real function to call for a given tool name."""
    if name == "add_task":
        return add_task(tool_input["description"])
    elif name == "list_tasks":
        return list_tasks()
    elif name == "complete_task":
        return complete_task(tool_input["number"])
    return "Unknown tool."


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