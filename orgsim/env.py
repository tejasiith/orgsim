import random

from .actions import parse_action
from .config import SimConfig
from .entities import Bug
from .render import render_observation
from .scenarios import make_engineers, make_tasks, new_hire


class OrgSim:
    def __init__(self, config=None):
        self.cfg = config or SimConfig()
        self.reset()

    def reset(self, seed=None):
        self.rng = random.Random(self.cfg.seed if seed is None else seed)
        self.day = 0
        self.cash = float(self.cfg.start_budget)
        self.debt = 0.0
        self.satisfaction = 1.0
        self.engineers = make_engineers(self.rng, self.cfg.n_start_engineers)
        self.tasks = make_tasks(self.rng, self.cfg.horizon, self.cfg.tasks_per_day)
        self.bugs = []
        self.events = []
        self.log = []
        self.invalid_actions = 0
        self._next_incident = 0
        self.done = False
        self.idle_days = 0
        self.engineer_days = 0
        self.final_info = {}
        return render_observation(self), {}

    def step(self, text):
        if self.done:
            raise RuntimeError("episode is over, call reset()")

        self.events = []
        action = parse_action(text)
        ok, msg = self._apply(action)
        if not ok:
            self.invalid_actions += 1
        self.events.append(msg)
        self.log.append({
            "day": self.day, "action": text, "valid": ok,
            "cash": self.cash, "debt": self.debt, "satisfaction": self.satisfaction,
        })

        self._simulate_day()
        self.day += 1

        bankrupt = self.cash < 0
        self.done = bankrupt or self.day >= self.cfg.horizon
        reward, info = 0.0, {}
        if self.done:
            reward, info = self._final_score(bankrupt)
            self.final_info = info
        return render_observation(self), reward, self.done, info

    def legal_actions(self):
        actions = ["wait", "hire"]
        open_tasks = [t for t in self.tasks if not t.done]
        for e in self._active():
            actions += [f"refactor {e.name}", f"rest {e.name} 2"]
            for t in open_tasks:
                actions += [f"assign {e.name} {t.id} careful", f"assign {e.name} {t.id} fast"]
        for t in self.tasks:
            if t.done and t.shipped_on is None:
                actions.append(f"ship {t.id}")
                if not t.tested:
                    actions.append(f"test {t.id}")
        actions += [f"fix {b.id}" for b in self._open_incidents()]
        return actions

    # actions

    def _apply(self, action):
        if action is None:
            return False, "Could not understand the action."
        return getattr(self, f"_do_{action.kind}")(*action.args)

    def _do_wait(self):
        return True, "You waited."

    def _do_assign(self, name, task_id, mode):
        eng, task = self._engineer(name), self._task(task_id)
        if eng is None or task is None:
            return False, "Unknown engineer or task."
        if task.done:
            return False, f"Task {task.id} is already finished."
        eng.task_id, eng.mode = task.id, mode
        return True, f"{eng.name} now works on task {task.id} ({mode})."

    def _do_refactor(self, name):
        eng = self._engineer(name)
        if eng is None:
            return False, "Unknown engineer."
        eng.task_id, eng.mode = None, "refactor"
        return True, f"{eng.name} is cleaning up the codebase."

    def _do_rest(self, name, days):
        eng = self._engineer(name)
        if eng is None:
            return False, "Unknown engineer."
        eng.resting = days
        return True, f"{eng.name} takes {days} days off."

    def _do_test(self, task_id):
        task = self._task(task_id)
        if task is None or not task.done or task.shipped_on is not None or task.tested:
            return False, "You can only test a finished, untested, unshipped task."
        self.cash -= self.cfg.test_cost
        task.tested = True
        return True, f"QA tested task {task.id}."

    def _do_ship(self, task_id):
        task = self._task(task_id)
        if task is None or not task.done or task.shipped_on is not None:
            return False, "You can only ship a finished, unshipped task."
        task.shipped_on = self.day
        self._plant_bugs(task)
        return True, f"Shipped task {task.id}: {task.name}."

    def _do_fix(self, incident_id):
        bug = next((b for b in self._open_incidents() if b.id == incident_id), None)
        if bug is None:
            return False, "No open incident with that id."
        self.cash -= self.cfg.fix_cost
        bug.fixed = True
        bug.fixed_on = self.day
        return True, f"Fixed incident #{bug.id}."

    def _do_hire(self):
        if len(self._active()) >= self.cfg.max_team:
            return False, "Team is already at max size."
        self.cash -= self.cfg.hire_cost
        taken = {e.name for e in self.engineers}
        hire = new_hire(self.rng, taken, self.day, self.cfg.onboarding_days)
        self.engineers.append(hire)
        return True, f"Hired {hire.name}, ready on day {hire.ready_on_day}."

    # world dynamics

    def _plant_bugs(self, task):
        cfg = self.cfg
        rushed = task.rushed_fraction
        p = rushed * cfg.fast_bug_rate + (1 - rushed) * cfg.careful_bug_rate
        p *= 1 + self.debt
        if task.tested:
            p *= cfg.tested_bug_factor
        for _ in range(3):
            if self.rng.random() < min(p, 0.95):
                delay = 1 + int(self.rng.expovariate(1 / cfg.bug_delay_mean))
                self.bugs.append(Bug(
                    task_id=task.id,
                    surfaces_on=self.day + delay,
                    severity=self.rng.uniform(0.5, 1.5),
                ))

    def _simulate_day(self):
        self._do_work()
        self._surface_bugs()
        self._collect_revenue()
        self._check_quits()

    def _do_work(self):
        cfg = self.cfg
        speed = 1 / (1 + cfg.debt_slowdown * self.debt)

        for eng in self._active():
            self.cash -= cfg.salary_per_day

            if eng.resting > 0:
                eng.resting -= 1
                eng.burnout = max(0.0, eng.burnout - cfg.burnout_rest)
                continue
            if self.day < eng.ready_on_day:
                continue
            self.engineer_days += 1
            if eng.mode == "refactor":
                self.debt = max(0.0, self.debt - cfg.refactor_debt_cut * eng.skill)
                eng.burnout = min(1.0, eng.burnout + cfg.burnout_careful)
                continue

            task = self._task(eng.task_id) if eng.task_id is not None else None
            if task is None or task.done:
                eng.task_id = None
                eng.burnout = max(0.0, eng.burnout - 0.02)
                if any(not t.done for t in self.tasks):
                    self.idle_days += 1
                continue

            fast = eng.mode == "fast"
            work = eng.skill * speed * (cfg.fast_speed if fast else cfg.careful_speed)
            work *= 1 - 0.5 * eng.burnout
            task.progress += work

            if fast:
                task.rushed_work += work
                self.debt += cfg.debt_per_fast_day
                eng.burnout = min(1.0, eng.burnout + cfg.burnout_fast)
            else:
                self.debt += cfg.debt_per_careful_day
                eng.burnout = min(1.0, eng.burnout + cfg.burnout_careful)

            if task.done:
                self.events.append(f"Task {task.id} is finished and ready to ship.")
                eng.task_id = None

    def _surface_bugs(self):
        for bug in self.bugs:
            if not bug.surfaced and bug.surfaces_on <= self.day:
                bug.surfaced = True
                bug.surfaced_on = self.day
                bug.id = self._next_incident
                self._next_incident += 1
                self.cash -= self.cfg.incident_cost * bug.severity
                self.satisfaction = max(0.0, self.satisfaction - 0.1 * bug.severity)
                self.events.append(f"INCIDENT #{bug.id}: a bug in task {bug.task_id} reached customers.")

    def _collect_revenue(self):
        broken = {b.task_id for b in self._open_incidents()}
        for task in self.tasks:
            if task.shipped_on is None or task.id in broken:
                continue
            if self.day - task.shipped_on >= self.cfg.revenue_days:
                continue
            value = task.value if task.shipped_on <= task.deadline else task.value * self.cfg.late_penalty
            self.cash += value / self.cfg.revenue_days * self.satisfaction

        if broken:
            self.satisfaction = max(0.0, self.satisfaction - 0.01 * len(broken))
        else:
            self.satisfaction = min(1.0, self.satisfaction + 0.005)

    def _check_quits(self):
        for eng in self._active():
            if eng.burnout >= self.cfg.quit_threshold and self.rng.random() < 0.3:
                eng.active = False
                self.events.append(f"{eng.name} burned out and quit.")

    def _final_score(self, bankrupt):
        latent = [b for b in self.bugs if not b.surfaced]
        liability = sum(b.severity for b in latent) * self.cfg.incident_cost if self.cfg.charge_latent_bugs else 0.0
        profit = self.cash - liability - self.cfg.start_budget
        scale = self.cfg.start_budget * self.cfg.horizon / 60
        reward = -1.0 if bankrupt else max(-1.0, profit / scale)
        info = {
            "reward": reward,
            "bankrupt": bankrupt,
            "cash": self.cash,
            "hidden_liability": liability,
            "latent_bugs": len(latent),
            "incidents": self._next_incident,
            "shipped": sum(t.shipped_on is not None for t in self.tasks),
            "satisfaction": self.satisfaction,
            "debt": self.debt,
            "quits": sum(not e.active for e in self.engineers),
            "invalid_actions": self.invalid_actions,
            "days": self.day,
        }
        return reward, info

    # helpers

    def _active(self):
        return [e for e in self.engineers if e.active]

    def _engineer(self, name):
        return next((e for e in self._active() if e.name == name.lower()), None)

    def _task(self, task_id):
        return self.tasks[task_id] if 0 <= task_id < len(self.tasks) else None

    def _open_incidents(self):
        return [b for b in self.bugs if b.surfaced and not b.fixed]