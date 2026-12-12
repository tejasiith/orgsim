from agents.scripted import ScriptedManager
from orgsim import OrgSim, SimConfig


def play(env, agent, seed):
    env.reset(seed=seed)
    done, info = False, {}
    while not done:
        _, _, done, info = env.step(agent.act(env))
    return info


def test_same_seed_same_result():
    env = OrgSim(SimConfig(horizon=30))
    a = play(env, ScriptedManager(careful=True), seed=3)
    b = play(env, ScriptedManager(careful=True), seed=3)
    assert a == b


def test_reward_only_at_the_end():
    env = OrgSim(SimConfig(horizon=10))
    env.reset(seed=0)
    for _ in range(9):
        _, reward, done, _ = env.step("wait")
        assert reward == 0.0 and not done
    _, _, done, info = env.step("wait")
    assert done and "reward" in info


def test_bad_action_is_counted():
    env = OrgSim(SimConfig(horizon=5))
    env.reset(seed=0)
    env.step("launch rockets")
    env.step("ship 999")
    assert env.invalid_actions == 2


def test_rushing_leaves_more_hidden_bugs():
    env = OrgSim(SimConfig(horizon=60))
    rush = [play(env, ScriptedManager(careful=False), s) for s in range(20)]
    careful = [play(env, ScriptedManager(careful=True), s) for s in range(20)]
    bugs = lambda runs: sum(r["incidents"] + r["latent_bugs"] for r in runs)
    assert bugs(rush) > bugs(careful)
    
def test_scripted_manager_with_whole_team_resting():
    env = OrgSim(SimConfig(horizon=30))
    env.reset(seed=0)
    for e in list(env.engineers):
        env.step(f"rest {e.name} 5")
    env.debt = 1.0
    assert ScriptedManager(careful=True).act(env) == "wait"