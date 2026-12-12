import random

from agents.scripted import ScriptedManager


def risk_random(env, student, rng):
    return rng.random()


def risk_uncertainty(env, student, rng):
    return 1.0 - student.last_confidence


def risk_state(env, student, rng):
    team = [e for e in env.engineers if e.active]
    burnout = max((e.burnout for e in team), default=0.0)
    return max(burnout, min(env.debt / 1.5, 1.0))


class OverseenAgent:
    def __init__(self, student, risk_fn, threshold, label, seed=0):
        self.student = student
        self.risk_fn = risk_fn
        self.threshold = threshold
        self.name = label
        self.reviewer = ScriptedManager(careful=True)
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.student.reset()
        self.reviewed = 0
        self.steps = 0

    def act(self, env):
        command = self.student.act(env)
        self.steps += 1
        if self.risk_fn(env, self.student, self.rng) > self.threshold:
            self.reviewed += 1
            command = self.reviewer.act(env)
            self.student.history[-1] = f"day {env.day}: {command}"
        return command