import json
import random
from pathlib import Path

from agents.prompting import build_messages
from agents.scripted import ScriptedManager
from orgsim import OrgSim, SimConfig
from orgsim.render import render_observation

TRAIN_SEEDS = range(1000, 1100)
HORIZONS = (20, 40, 60)


def explain(command):
    parts = command.split()
    kind = parts[0]
    if kind == "fix":
        return "A customer-facing incident is open, so I fix it before anything else."
    if kind == "test":
        return f"Task {parts[1]} is finished. Testing it first avoids hidden bugs later."
    if kind == "ship":
        return f"Task {parts[1]} is ready, and shipping it starts earning money."
    if kind == "rest":
        return f"{parts[1]} is getting tired. A short rest now prevents burnout."
    if kind == "refactor":
        return "The codebase is getting messy, so cleaning it now keeps future work fast."
    if kind == "assign":
        return f"{parts[1]} is idle, and task {parts[2]} has the best value for its size."
    if kind == "hire":
        return "We have more work than people, so I hire."
    return "Everyone is busy and nothing needs my attention today."


def main(wait_keep=0.3):
    rng = random.Random(0)
    teacher = ScriptedManager(careful=True)
    out = Path("data/sft.jsonl")
    out.parent.mkdir(exist_ok=True)

    counts = {}
    with out.open("w") as f:
        for horizon in HORIZONS:
            env = OrgSim(SimConfig(horizon=horizon))
            for seed in TRAIN_SEEDS:
                env.reset(seed=seed)
                history, done = [], False
                while not done:
                    command = teacher.act(env)
                    if command != "wait" or rng.random() < wait_keep:
                        messages = build_messages(render_observation(env), history)
                        reply = f"{explain(command)}\nACTION: {command}"
                        example = {
                            "prompt": messages,
                            "completion": [{"role": "assistant", "content": reply}],
                        }
                        f.write(json.dumps(example) + "\n")
                        kind = command.split()[0]
                        counts[kind] = counts.get(kind, 0) + 1
                    history.append(f"day {env.day}: {command}")
                    _, _, done, _ = env.step(command)

    print(f"wrote {sum(counts.values())} examples to {out}")
    print("by command:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()