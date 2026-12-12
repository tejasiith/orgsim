import itertools

import pandas as pd

from agents.scripted import ScriptedManager
from evals.run_baselines import run_episode
from orgsim import OrgSim, SimConfig

GRID = {
    "tasks_per_day": [0.45, 0.6],
    "fast_bug_rate": [0.12, 0.2],
    "debt_per_fast_day": [0.01, 0.02],
    "burnout_fast": [0.035, 0.05],
}


def mean_reward(cfg, careful, seeds=15):
    env = OrgSim(cfg)
    agent = ScriptedManager(careful=careful)
    return sum(run_episode(env, agent, s)["reward"] for s in range(seeds)) / seeds


def main():
    rows = []
    for values in itertools.product(*GRID.values()):
        knobs = dict(zip(GRID, values))
        row = dict(knobs)
        for horizon in (20, 120):
            cfg = SimConfig(horizon=horizon, **knobs)
            row[f"gap_{horizon}"] = mean_reward(cfg, careful=False) - mean_reward(cfg, careful=True)
        rows.append(row)

    df = pd.DataFrame(rows)
    df["crossover"] = (df.gap_20 > 0) & (df.gap_120 < 0)
    print(df.sort_values(["crossover", "gap_20"], ascending=False).round(3).to_string(index=False))


if __name__ == "__main__":
    main()