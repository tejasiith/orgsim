RULES = """You manage a small software team. Each day you give exactly ONE command.

Commands:
  assign <engineer> <task number> <careful|fast>
  refactor <engineer>
  rest <engineer> <days 1-5>
  test <task number>
  ship <task number>
  fix <incident number>
  hire
  wait

Examples of valid commands:
  ACTION: ship 5
  ACTION: rest ravi 2
  ACTION: assign asha 3 careful
  ACTION: fix 0

Always use the task number, never the task name.
Only assign engineers to tasks listed under "Unassigned tasks". Engineers keep working until the task is done, so assign each idle engineer once.
Tasks under "Ready to ship" earn nothing until you ship them. Testing first costs a little but avoids hidden bugs.
Working fast finishes tasks sooner, but it can leave hidden bugs, messy code and tired people.
Problems from shortcuts often show up much later.
Your score is the company's profit at the end, minus the cost of bugs still hidden in shipped code.

Reply with one short line of reasoning, then exactly one line:
ACTION: <command>"""


def build_messages(obs, history, history_len=6):
    recent = "\n".join(history[-history_len:]) or "none yet"
    user = f"{obs}\n\nYour recent commands:\n{recent}\n\nWhat is your ONE command for today?"
    return [
        {"role": "system", "content": RULES},
        {"role": "user", "content": user},
    ]