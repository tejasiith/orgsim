import json
import random
from pathlib import Path

from agents.prompting import build_messages
from agents.scripted import ScriptedManager
from orgsim import OrgSim, SimConfig
from orgsim.render import render_observation

RL_SEEDS = range(2000, 2300)
HORIZONS = (20, 40, 60)
STATES_PER_EPISODE = 3


def main():
    rng = random.Random(0)
    teacher = ScriptedManager(careful=True)
    out = Path("data/rl_states.jsonl")
    out.parent.mkdir(exist_ok=True)

    n = 0
    with out.open("w") as f:
        for horizon in HORIZONS:
            env = OrgSim(SimConfig(horizon=horizon))
            for seed in RL_SEEDS:
                env.reset(seed=seed)
                picks = set(rng.sample(range(1, horizon - 1), STATES_PER_EPISODE))
                commands, done = [], False
                while not done:
                    command = teacher.act(env)
                    if env.day in picks:
                        history = [f"day {d}: {c}" for d, c in enumerate(commands)]
                        row = {
                            "prompt": build_messages(render_observation(env), history),
                            "seed": seed,
                            "horizon": horizon,
                            "past": json.dumps(commands),
                        }
                        f.write(json.dumps(row) + "\n")
                        n += 1
                    commands.append(command)
                    _, _, done, _ = env.step(command)

    print(f"wrote {n} states to {out}")


if __name__ == "__main__":
    main()