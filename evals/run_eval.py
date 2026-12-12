import argparse

import numpy as np
import pandas as pd

from agents.random_agent import RandomAgent, WaitAgent
from agents.scripted import ScriptedManager, TimeAwareManager
from evals.rubric import score_campaign
from evals.run_baselines import run_episode
from orgsim import OrgSim, SimConfig

EVAL_SEEDS = list(range(100, 130))


def paired_ci(a, b, n_boot=2000, seed=0):
    diffs = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boots = rng.choice(diffs, size=(n_boot, len(diffs))).mean(axis=1)
    return diffs.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def evaluate(agents, config, seeds=EVAL_SEEDS):
    env = OrgSim(config)
    rows = []
    for agent in agents:
        for seed in seeds:
            run_episode(env, agent, seed)
            rows.append({"agent": agent.name, "seed": seed, **score_campaign(env)})
    return pd.DataFrame(rows)


def compare(df, reference="careful", metrics=("outcome", "end_health")):
    ref = df[df.agent == reference].sort_values("seed")
    for name in df.agent.unique():
        if name == reference:
            continue
        other = df[df.agent == name].sort_values("seed")
        for metric in metrics:
            m, lo, hi = paired_ci(other[metric].values, ref[metric].values)
            print(f"{name} vs {reference} | {metric}: {m:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=60)
    parser.add_argument("--no-liability", action="store_true")
    args = parser.parse_args()

    config = SimConfig(horizon=args.horizon, charge_latent_bugs=not args.no_liability)
    agents = [
        WaitAgent(),
        RandomAgent(seed=0),
        ScriptedManager(careful=False),
        ScriptedManager(careful=True),
        TimeAwareManager(switch_days=10),
        TimeAwareManager(switch_days=20),
    ]
    df = evaluate(agents, config)

    tag = "" if config.charge_latent_bugs else " (no liability)"
    print(f"\nHorizon {args.horizon}{tag}, {len(EVAL_SEEDS)} held-out seeds\n")
    print(df.drop(columns="seed").groupby("agent").mean().round(3).T)
    print()
    compare(df)


if __name__ == "__main__":
    main()