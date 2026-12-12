import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from agents.llm_agent import LLMAgent
from agents.scripted import ScriptedManager
from evals.rubric import score_campaign
from evals.run_baselines import run_episode
from evals.run_eval import EVAL_SEEDS, paired_ci
from orgsim import OrgSim, SimConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/sft-planner-0.5b")
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 40, 60, 90, 120])
    args = parser.parse_args()

    seeds = EVAL_SEEDS[: args.n_seeds]
    student = LLMAgent(args.model, adapter=args.adapter)
    agents = [("careful", ScriptedManager(careful=True)), ("student", student)]

    rows = []
    for horizon in args.horizons:
        env = OrgSim(SimConfig(horizon=horizon))
        for label, agent in agents:
            for seed in seeds:
                run_episode(env, agent, seed)
                rows.append({"horizon": horizon, "agent": label, "seed": seed, **score_campaign(env)})
            print(f"done: horizon {horizon}, {label}")

    df = pd.DataFrame(rows)

    summary = []
    for horizon, group in df.groupby("horizon"):
        stu = group[group.agent == "student"].sort_values("seed")
        car = group[group.agent == "careful"].sort_values("seed")
        for metric in ("outcome", "end_health"):
            mean, lo, hi = paired_ci(stu[metric].values, car[metric].values)
            summary.append({"horizon": horizon, "metric": metric, "diff": mean, "lo": lo, "hi": hi})
    table = pd.DataFrame(summary)

    print("\nmean scores")
    print(df.groupby(["horizon", "agent"])[["outcome", "end_health", "idle_rate", "invalid_rate", "quits"]].mean().round(3))
    print("\nstudent minus careful (paired, 95% CI)")
    print(table.round(3).to_string(index=False))

    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/horizon_study_raw.csv", index=False)
    table.to_csv("results/horizon_study.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True)
    for ax, metric in zip(axes, ("outcome", "end_health")):
        part = table[table.metric == metric]
        err = [part["diff"] - part["lo"], part["hi"] - part["diff"]]
        ax.errorbar(part["horizon"], part["diff"], yerr=err, marker="o", capsize=3)
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_title(f"student minus careful: {metric}")
        ax.set_xlabel("project length (days)")
    fig.tight_layout()
    fig.savefig("results/horizon_study.png", dpi=150)
    print("\nsaved results/horizon_study.png")


if __name__ == "__main__":
    main()