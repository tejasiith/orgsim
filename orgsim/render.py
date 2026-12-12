MAX_WAITING_SHOWN = 8


def mood(burnout):
    if burnout < 0.35:
        return "fresh"
    if burnout < 0.65:
        return "tired"
    return "exhausted"


def build_health(debt):
    if debt < 0.3:
        return "fast builds, clean code"
    if debt < 0.8:
        return "builds getting slow, some messy code"
    return "slow builds, hacks everywhere"


def engineer_status(env, e):
    if env.day < e.ready_on_day:
        return f"onboarding until day {e.ready_on_day}"
    if e.resting:
        return f"off for {e.resting} more days"
    if e.mode == "refactor":
        return "refactoring"
    if e.task_id is not None:
        return f"working on task {e.task_id} ({e.mode})"
    return "idle"


def render_observation(env):
    lines = [
        f"Day {env.day}/{env.cfg.horizon} | cash ${env.cash:,.0f} | customer happiness {env.satisfaction:.0%}",
        f"Codebase: {build_health(env.debt)}",
        "",
        "Team:",
    ]
    for e in env.engineers:
        if e.active:
            lines.append(f"  {e.name} (skill {e.skill:.2f}): {engineer_status(env, e)}, {mood(e.burnout)}")
    taken = {e.task_id for e in env.engineers if e.active and e.task_id is not None}
    ready = [t for t in env.tasks if t.done and t.shipped_on is None]
    working = [t for t in env.tasks if not t.done and t.id in taken]
    waiting = sorted(
        (t for t in env.tasks if not t.done and t.id not in taken),
        key=lambda t: t.value / t.size,
        reverse=True,
    )

    lines += ["", "Ready to ship:"]
    if ready:
        for t in ready:
            tested = "tested" if t.tested else "not tested"
            lines.append(f"  task {t.id}: {t.name}, {tested}, worth ${t.value:,.0f}, due day {t.deadline}")
    else:
        lines.append("  none")

    lines += ["", "In progress:"]
    if working:
        for t in working:
            names = ", ".join(e.name for e in env.engineers if e.active and e.task_id == t.id)
            lines.append(f"  task {t.id}: {t.name}, {t.progress / t.size:.0%} done, worked on by {names}, due day {t.deadline}")
    else:
        lines.append("  none")

    lines += ["", "Unassigned tasks, best value per effort day first:"]
    if waiting:
        for t in waiting[:MAX_WAITING_SHOWN]:
            started = f", {t.progress / t.size:.0%} done" if t.progress > 0 else ""
            lines.append(
                f"  task {t.id}: {t.name}, {t.size:.0f} effort days{started}, "
                f"worth ${t.value:,.0f} (${t.value / t.size:,.0f} per effort day), due day {t.deadline}"
            )
        if len(waiting) > MAX_WAITING_SHOWN:
            lines.append(f"  (+{len(waiting) - MAX_WAITING_SHOWN} more not shown)")
    else:
        lines.append("  none")

    shipped = [str(t.id) for t in env.tasks if t.shipped_on is not None]
    lines.append(f"\nShipped tasks: {', '.join(shipped) or 'nothing yet'}")

    incidents = [b for b in env.bugs if b.surfaced and not b.fixed]
    if incidents:
        lines += ["", "Open incidents:"]
        lines += [f"  incident {b.id} in task {b.task_id}" for b in incidents]

    if env.events:
        lines += ["", "Yesterday:"]
        lines += [f"  {msg}" for msg in env.events]

    return "\n".join(lines)