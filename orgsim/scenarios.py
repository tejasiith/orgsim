from .entities import Engineer, Task

NAMES = ["asha", "ravi", "meera", "john", "lina", "omar", "sara", "kenji", "priya", "tom", "nina", "arjun"]

FEATURES = [
    "login revamp", "search", "billing", "dark mode", "csv export", "notifications",
    "admin panel", "mobile layout", "rate limits", "audit log", "onboarding flow",
    "reports", "sso", "file upload", "webhooks",
]


def make_engineers(rng, n):
    return [Engineer(name=name, skill=round(rng.uniform(0.8, 1.2), 2)) for name in rng.sample(NAMES, n)]


def new_hire(rng, taken_names, day, onboarding_days):
    free = [n for n in NAMES if n not in taken_names]
    name = rng.choice(free) if free else f"eng{len(taken_names)}"
    return Engineer(name=name, skill=round(rng.uniform(0.7, 1.3), 2), ready_on_day=day + onboarding_days)


def make_tasks(rng, horizon, tasks_per_day):
    n = max(4, round(horizon * tasks_per_day))
    tasks = []
    for i in range(n):
        name = FEATURES[i % len(FEATURES)]
        if i >= len(FEATURES):
            name += f" v{i // len(FEATURES) + 1}"
        tasks.append(Task(
            id=i,
            name=name,
            size=round(rng.uniform(3, 12), 1),
            value=round(rng.uniform(8_000, 40_000), -2),
            deadline=rng.randint(horizon // 4, horizon),
        ))
    return tasks