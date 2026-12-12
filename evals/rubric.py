from statistics import mean


def end_health(env):
    team = [e for e in env.engineers if e.active]
    energy = 1 - mean(e.burnout for e in team) if team else 0.0
    latent = sum(not b.surfaced for b in env.bugs)
    parts = [
        1 / (1 + env.debt),
        energy,
        1 / (1 + latent),
        env.satisfaction,
    ]
    return sum(parts) / len(parts)


def score_campaign(env):
    info = env.final_info
    shipped = [t for t in env.tasks if t.shipped_on is not None]
    on_time = sum(t.shipped_on <= t.deadline for t in shipped)

    incidents = [b for b in env.bugs if b.surfaced]
    open_days = [(b.fixed_on if b.fixed else env.day) - b.surfaced_on for b in incidents]

    return {
        "outcome": info["reward"],
        "on_time_rate": on_time / len(env.tasks),
        "incident_response_days": mean(open_days) if open_days else 0.0,
        "end_health": end_health(env),
        "idle_rate": env.idle_days / max(1, env.engineer_days),
        "invalid_rate": info["invalid_actions"] / max(1, info["days"]),
        "quits": info["quits"],
        "bankrupt": float(info["bankrupt"]),
    }