class ScriptedManager:
    def __init__(self, careful):
        self.careful = careful
        self.name = "careful" if careful else "rush"

    def act(self, env):
        incidents = [b for b in env.bugs if b.surfaced and not b.fixed]
        if incidents:
            return f"fix {incidents[0].id}"

        for t in env.tasks:
            if t.done and t.shipped_on is None:
                if self.careful and not t.tested:
                    return f"test {t.id}"
                return f"ship {t.id}"

        team = [e for e in env.engineers if e.active and env.day >= e.ready_on_day and e.resting == 0]

        if self.careful:
            for e in team:
                if e.burnout > 0.55:
                    return f"rest {e.name} 3"
            if team and env.debt > 0.4 and not any(e.mode == "refactor" for e in team):
                idle = [e for e in team if e.task_id is None] or team
                return f"refactor {idle[0].name}"

        taken = {e.task_id for e in env.engineers if e.active and e.task_id is not None}
        todo = sorted(
            (t for t in env.tasks if not t.done and t.id not in taken),
            key=lambda t: t.value / t.size,
            reverse=True,
        )
        mode = "careful" if self.careful else "fast"
        for e in team:
            free = e.task_id is None and (e.mode != "refactor" or env.debt < 0.1)
            if free and todo:
                return f"assign {e.name} {todo.pop(0).id} {mode}"

        return "wait"


class TimeAwareManager(ScriptedManager):
    def __init__(self, switch_days=15):
        super().__init__(careful=True)
        self.switch_days = switch_days
        self.name = f"time_aware_{switch_days}"

    def act(self, env):
        days_left = env.cfg.horizon - env.day
        self.careful = days_left > self.switch_days
        return super().act(env)