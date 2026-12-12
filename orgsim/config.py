from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    horizon: int = 60
    tasks_per_day: float = 0.45
    start_budget: float = 120_000
    max_team: int = 6
    n_start_engineers: int = 3
    salary_per_day: float = 400
    hire_cost: float = 8_000
    onboarding_days: int = 5

    careful_speed: float = 1.0
    fast_speed: float = 1.6
    careful_bug_rate: float = 0.08
    fast_bug_rate: float = 0.12
    tested_bug_factor: float = 0.3
    bug_delay_mean: float = 12.0

    debt_per_careful_day: float = 0.005
    debt_per_fast_day: float = 0.02
    debt_slowdown: float = 0.5
    refactor_debt_cut: float = 0.15

    burnout_careful: float = 0.015
    burnout_fast: float = 0.05
    burnout_rest: float = 0.25
    quit_threshold: float = 0.85

    test_cost: float = 1_500
    fix_cost: float = 3_000
    incident_cost: float = 6_000
    revenue_days: int = 30
    late_penalty: float = 0.5
    seed: int = 0
    charge_latent_bugs: bool = True