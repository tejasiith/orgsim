import copy
import json
import random

from agents.llm_agent import extract_command
from agents.scripted import ScriptedManager
from orgsim import OrgSim, SimConfig

INVALID_PENALTY = 0.3
N_FUTURES = 3


def completion_text(completion):
    if isinstance(completion, list):
        return completion[-1]["content"]
    return completion


def replay(seed, horizon, past_commands, charge_latent_bugs=True):
    env = OrgSim(SimConfig(horizon=horizon, charge_latent_bugs=charge_latent_bugs))
    env.reset(seed=seed)
    for past in past_commands:
        env.step(past)
    return env


def teacher_command(seed, horizon, past_commands):
    env = replay(seed, horizon, past_commands)
    return ScriptedManager(careful=True).act(env)


def rollout_value(seed, horizon, past_commands, command, charge_latent_bugs=True, n_futures=N_FUTURES):
    base = replay(seed, horizon, past_commands, charge_latent_bugs)
    values, invalid = [], False

    for k in range(n_futures):
        env = copy.deepcopy(base)
        env.rng = random.Random(seed * 1000 + len(past_commands) * 10 + k)
        _, _, done, info = env.step(command)
        invalid = invalid or env.invalid_actions > 0

        teacher = ScriptedManager(careful=True)
        while not done:
            _, _, done, info = env.step(teacher.act(env))
        values.append(info["reward"])

    return sum(values) / len(values), invalid


def make_reward_fn(charge_latent_bugs=True):
    def reward_fn(prompts, completions, seed, horizon, past, **kwargs):
        rewards = []
        for completion, s, h, p in zip(completions, seed, horizon, past):
            command = extract_command(completion_text(completion))
            value, invalid = rollout_value(s, h, json.loads(p), command, charge_latent_bugs)
            rewards.append(value - (INVALID_PENALTY if invalid else 0.0))
        return rewards

    return reward_fn