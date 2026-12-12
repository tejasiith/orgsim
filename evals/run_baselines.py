import pandas as pd

from agents.random_agent import RandomAgent
from agents.scripted import ScriptedManager
from orgsim import OrgSim, SimConfig


def run_episode(env, agent, seed):
    env.reset(seed=seed)
    if hasattr(agent, "reset"):
        agent.reset()
    done, info = False, {}
    while not done:
        _, _, done, info = env.step(agent.act(env))
    return info


def main():
    agents = [RandomAgent(seed=0), ScriptedManager(careful=False), ScriptedManager(careful=True)]
    rows = []
    for horizon in (20, 60, 120):
        env = OrgSim(SimConfig(horizon=horizon))
        for agent in agents:
            for seed in range(30):
                info = run_episode(env, agent, seed)
                rows.append({"agent": agent.name, "horizon": horizon, "seed": seed, **info})

    df = pd.DataFrame(rows)
    cols = ["reward", "shipped", "incidents", "latent_bugs", "quits", "bankrupt"]
    print(df.groupby(["horizon", "agent"])[cols].mean().round(2))


if __name__ == "__main__":
    main()