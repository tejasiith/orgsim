import argparse

from agents.llm_agent import LLMAgent
from orgsim import OrgSim, SimConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    env = OrgSim(SimConfig(horizon=args.horizon))
    agent = LLMAgent(args.model)
    env.reset(seed=args.seed)
    agent.reset()

    done, info = False, {}
    while not done:
        command = agent.act(env)
        print(f"--- day {env.day} ---")
        print(agent.transcript[-1]["reply"].strip())
        _, _, done, info = env.step(command)
        print(f">> {env.events[0]}\n")

    print(info)


if __name__ == "__main__":
    main()