import argparse

from agents.planner import LookaheadPlanner
from agents.scripted import ScriptedManager
from evals.run_eval import EVAL_SEEDS, compare, evaluate
from orgsim import SimConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--n-seeds", type=int, default=10)
    args = parser.parse_args()

    agents = [ScriptedManager(careful=True), LookaheadPlanner()]
    df = evaluate(agents, SimConfig(horizon=args.horizon), EVAL_SEEDS[: args.n_seeds])

    print(f"\nHorizon {args.horizon}, {args.n_seeds} held-out seeds\n")
    print(df.drop(columns="seed").groupby("agent").mean().round(3).T)
    print()
    compare(df, metrics=("outcome", "end_health", "on_time_rate"))


if __name__ == "__main__":
    main()