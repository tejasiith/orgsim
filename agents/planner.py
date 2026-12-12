import copy
import random

from agents.scripted import ScriptedManager


class LookaheadPlanner:
    def __init__(self, n_futures=3, margin=0.01):
        self.name = "planner"
        self.n_futures = n_futures
        self.margin = margin
        self.continuation = ScriptedManager(careful=True)

    def value(self, env, command):
        total = 0.0
        for k in range(self.n_futures):
            sim = copy.deepcopy(env)
            sim.rng = random.Random(1_000_003 * (env.day + 1) + k)
            _, _, done, info = sim.step(command)
            while not done:
                _, _, done, info = sim.step(self.continuation.act(sim))
            total += info["reward"]
        return total / self.n_futures

    def act(self, env):
        fallback = self.continuation.act(env)
        candidates = set(env.legal_actions()) | {fallback}
        scores = {c: self.value(env, c) for c in candidates}
        best = max(scores, key=scores.get)
        if scores[best] - scores[fallback] < self.margin:
            return fallback
        return best