import json
import os
import random
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from agents.planner import LookaheadPlanner
from agents.prompting import build_messages
from orgsim import OrgSim, SimConfig
from orgsim.render import render_observation

SEEDS_PER_HORIZON = {20: 60, 40: 40, 60: 30}
FIRST_SEED = 3000
WAIT_KEEP = 0.3


def explain(command):
    parts = command.split()
    kind = parts[0]
    if kind == "fix":
        return "A customer-facing incident is open, so I fix it first."
    if kind == "test":
        return f"Task {parts[1]} is finished. Testing it first avoids hidden bugs later."
    if kind == "ship":
        return f"Task {parts[1]} is ready, and shipping it starts earning money."
    if kind == "rest":
        return f"{parts[1]} is getting tired. A short rest now prevents burnout."
    if kind == "refactor":
        return "The codebase is getting messy, so cleaning it now keeps future work fast."
    if kind == "hire":
        return "More hands will help clear the backlog."
    if kind == "assign":
        return "Looking ahead, this schedule gives the best result by the end of the project."
    return "Everyone is busy and nothing needs my attention today."


def play(job):
    horizon, seed = job
    env = OrgSim(SimConfig(horizon=horizon))
    planner = LookaheadPlanner()
    env.reset(seed=seed)

    rows, history, done = [], [], False
    while not done:
        messages = build_messages(render_observation(env), history)
        command = planner.act(env)
        rows.append((messages, command))
        history.append(f"day {env.day}: {command}")
        _, _, done, _ = env.step(command)
    return rows


def main():
    jobs = [
        (horizon, FIRST_SEED + i)
        for horizon, n in SEEDS_PER_HORIZON.items()
        for i in range(n)
    ]
    workers = max(1, (os.cpu_count() or 2) - 2)
    print(f"{len(jobs)} games on {workers} workers")

    rng = random.Random(0)
    out = Path("data/sft_planner.jsonl")
    counts = Counter()

    with Pool(workers) as pool, out.open("w") as f:
        for done_games, rows in enumerate(pool.imap_unordered(play, jobs), 1):
            for messages, command in rows:
                if command == "wait" and rng.random() > WAIT_KEEP:
                    continue
                example = {
                    "prompt": messages,
                    "completion": [{"role": "assistant", "content": f"{explain(command)}\nACTION: {command}"}],
                }
                f.write(json.dumps(example) + "\n")
                counts[command.split()[0]] += 1
            if done_games % 10 == 0:
                print(f"finished {done_games}/{len(jobs)} games")

    print(f"\nwrote {sum(counts.values())} examples to {out}")
    print("by command:", dict(counts.most_common()))


if __name__ == "__main__":
    main()