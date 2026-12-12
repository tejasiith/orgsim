from dataclasses import dataclass


@dataclass
class Action:
    kind: str
    args: tuple


def parse_action(text):
    parts = text.strip().lower().split()
    if not parts:
        return None
    kind, rest = parts[0], parts[1:]

    try:
        if kind in ("wait", "hire") and not rest:
            return Action(kind, ())
        if kind == "assign" and len(rest) == 3 and rest[2] in ("fast", "careful"):
            return Action(kind, (rest[0], int(rest[1]), rest[2]))
        if kind == "refactor" and len(rest) == 1:
            return Action(kind, (rest[0],))
        if kind == "rest" and len(rest) == 2 and 1 <= int(rest[1]) <= 5:
            return Action(kind, (rest[0], int(rest[1])))
        if kind in ("test", "ship", "fix") and len(rest) == 1:
            return Action(kind, (int(rest[0]),))
    except ValueError:
        return None
    return None