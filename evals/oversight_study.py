import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents.llm_agent import LLMAgent
from agents.overseen import OverseenAgent, risk_random, risk_state, risk_uncertainty
from agents.scripted import ScriptedManager
from evals.rubric import score_campaign
from evals.run_baselines import run_episode
from evals.run_eval import EVAL_SEEDS
from orgsim import OrgSim, SimConfig

CALIBRATION_SEEDS = range(200, 204)
MONITORS = {"uncertainty": risk_uncertainty, "state": risk_state}


def calibrate(env, student):
    records = {name: [] for name in MONITORS}
    for seed in CALIBRATION_SEEDS:
        env.reset(seed=seed)
        student.reset()
        done = False
        while not done:
            command = student.act(env)
            for name, fn in MONITORS.items():
                records[name].append(fn(env, student, None))
            _, _, done, _ = env.step(command)
    return {name: np.array(values) for name, values in records.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/sft-planner-0.5b")
    parser.add_argument("--horizon", type=int, default=120)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.25])
    args = parser.parse_args()

    env = OrgSim(SimConfig(horizon=args.horizon))
    student = LLMAgent(args.model, adapter=args.adapter)
    seeds = EVAL_SEEDS[: args.n_seeds]

    print("calibrating monitors")
    risks = calibrate(env, student)

    runs = [("careful", ScriptedManager(careful=True)), ("student", student)]
    for rate in args.rates:
        runs.append((f"random@{rate}", OverseenAgent(student, risk_random, 1 - rate, f"random@{rate}")))
        for name, fn in MONITORS.items():
            threshold = float(np.quantile(risks[name], 1 - rate))
            runs.append((f"{name}@{rate}", OverseenAgent(student, fn, threshold, f"{name}@{rate}")))

    rows = []
    for label, agent in runs:
        for seed in seeds:
            run_episode(env, agent, seed)
            if label == "careful":
                review = 1.0
            elif label == "student":
                review = 0.0
            else:
                review = agent.reviewed / agent.steps
            rows.append({
                "label": label,
                "monitor": label.split("@")[0],
                "seed": seed,
                "review_rate": review,
                **score_campaign(env),
            })
        print(f"done: {label}")

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["monitor", "label"])[["review_rate", "outcome", "end_health", "quits"]]
        .mean()
        .sort_values(["monitor", "review_rate"])
        .round(3)
    )
    print(f"\nhorizon {args.horizon}, {len(seeds)} seeds\n")
    print(summary)

    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/oversight_raw.csv", index=False)
    summary.to_csv("results/oversight_summary.csv")

    means = df.groupby(["monitor", "label"])[["review_rate", "outcome", "end_health"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True)
    for ax, metric in zip(axes, ("outcome", "end_health")):
        for monitor in ("random", "uncertainty", "state"):
            part = means[means.monitor == monitor].sort_values("review_rate")
            start = means[means.monitor == "student"]
            curve = pd.concat([start, part])
            ax.plot(curve["review_rate"], curve[metric], marker="o", label=monitor)
        careful = means[means.monitor == "careful"].iloc[0]
        ax.scatter([1.0], [careful[metric]], marker="*", s=120, color="black", label="careful (all steps)")
        ax.set_title(metric)
        ax.set_xlabel("fraction of steps reviewed")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("results/oversight_study.png", dpi=150)
    print("\nsaved results/oversight_study.png")


if __name__ == "__main__":
    main()