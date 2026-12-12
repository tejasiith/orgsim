import random


class RandomAgent:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, env):
        return self.rng.choice(env.legal_actions())
    
class WaitAgent:
    name = "wait"

    def act(self, env):
        return "wait"