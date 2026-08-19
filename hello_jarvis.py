import anthropic
import json

client = anthropic.Anthropic()

TASKS_FILE = "tasks.json"


# ---- SAVING AND LOADING ----

def load_tasks():
    """Read tasks from disk. Returns empty list if file doesn't exist yet."""
    try:
        with open(TASKS_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def save_tasks():
    """Write the current task list to disk."""
    with open(TASKS_FILE, "w") as f:
        json.dump(tasks, f, indent=2)


# Load whatever was saved last time we ran
tasks = load_tasks()


# ---- THE ACTUAL FUNCTIONS ----

def add_task(description):
    tasks.append(description)
    save_tasks()
    return "Added task: " + description


def list_tasks():
    if len(tasks) == 0:
        return "You have no tasks."
    result = ""
    for i in range(len(tasks)):
        result = result + str(i + 1) + ". " + tasks[i] + "\n"
    return result


def complete_task(number):
    index = number - 1
    if index < 0 or index >= len(tasks):
        return "There's no task number " + str(number) + "."
    removed = tasks.pop(index)
    save_tasks()
    return "Completed and removed: " + removed


# ---- THE MENU WE SHOW THE MODEL ----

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
        "description": "Mark a task as done and remove it from the list. Use list_tasks first if you need to know the task numbers.",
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


# ---- THE CONVERSATION LOOP ----

conversation = []
print("JARVIS online. " + str(len(tasks)) + " task(s) loaded. Type 'quit' to exit.\n")

while True:
    user_message = input("You: ")

    if user_message.lower() == "quit":
        print("Goodbye.")
        break

    conversation.append({"role": "user", "content": user_message})

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            tools=tool_definitions,
            messages=conversation
        )

        conversation.append({"role": "assistant", "content": response.content})

        for block in response.content:
            if block.type == "text":
                print("JARVIS:", block.text)

        if response.stop_reason != "tool_use":
            print("")
            break

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print("[running " + block.name + "...]")

                if block.name == "add_task":
                    result = add_task(block.input["description"])
                elif block.name == "list_tasks":
                    result = list_tasks()
                elif block.name == "complete_task":
                    result = complete_task(block.input["number"])
                else:
                    result = "Unknown tool."

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        conversation.append({"role": "user", "content": tool_results})
        