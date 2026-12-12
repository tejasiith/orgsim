import argparse
import json
from pathlib import Path

from agents.llm_agent import LLMAgent
from agents.scripted import ScriptedManager
from evals.rubric import score_campaign
from evals.run_baselines import run_episode
from evals.run_eval import EVAL_SEEDS, compare
from orgsim import OrgSim, SimConfig

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--n-seeds", type=int, default=10)
    args = parser.parse_args()

    seeds = EVAL_SEEDS[: args.n_seeds]
    env = OrgSim(SimConfig(horizon=args.horizon))
    llm = LLMAgent(args.model, adapter=args.adapter)
    agents = [ScriptedManager(careful=False), ScriptedManager(careful=True), llm]

    out_dir = Path("results/transcripts")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for agent in agents:
        for seed in seeds:
            run_episode(env, agent, seed)
            rows.append({"agent": agent.name, "seed": seed, **score_campaign(env)})
            if agent is llm:
                path = out_dir / f"{llm.name}_h{args.horizon}_s{seed}.jsonl"
                with path.open("w") as f:
                    for step, entry in zip(env.log, llm.transcript):
                        f.write(json.dumps({**entry, "valid": step["valid"]}) + "\n")
            print(f"done: {agent.name} seed {seed}")

    df = pd.DataFrame(rows)
    print(df.drop(columns="seed").groupby("agent").mean().round(3).T)
    print()
    compare(df)


if __name__ == "__main__":
    main()