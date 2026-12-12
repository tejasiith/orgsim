from dataclasses import dataclass


@dataclass
class Engineer:
    name: str
    skill: float
    burnout: float = 0.0
    ready_on_day: int = 0
    task_id: int | None = None
    mode: str = "careful"
    resting: int = 0
    active: bool = True


@dataclass
class Task:
    id: int
    name: str
    size: float
    value: float
    deadline: int
    progress: float = 0.0
    rushed_work: float = 0.0
    tested: bool = False
    shipped_on: int | None = None

    @property
    def done(self):
        return self.progress >= self.size

    @property
    def rushed_fraction(self):
        return self.rushed_work / max(self.progress, 1e-9)


@dataclass
class Bug:
    task_id: int
    surfaces_on: int
    severity: float
    id: int | None = None
    surfaced: bool = False
    fixed: bool = False
    surfaced_on: int | None = None
    fixed_on: int | None = None