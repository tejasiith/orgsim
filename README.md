# OrgSim

A small simulated software company for testing AI agents on long projects.

I wanted to learn one thing. What happens when an agent manages work where the bad effects of a choice show up weeks later, and the score comes only at the end? In OrgSim, the agent is the manager of a small software team. Rushing gets work done faster, but it leaves hidden bugs, messy code and tired engineers. Those problems cost more later.

This repo has the environment, some simple baseline managers, a planner that looks ahead, a scorecard with more than one metric, a small language model (0.5B, LoRA) trained from the planner on one laptop GPU, and two studies: how the model gets worse as projects get longer, and how much help a reviewer can give.

Some of the results are negative. I kept them in, because they are part of what I learned.

## The short version

All comparisons use seeds that I never used for tuning or training. Intervals are 95% paired bootstrap intervals. "Health" means the state of the company at the end (code quality, tired engineers, hidden bugs, customer happiness), which is not part of the reward.

1. **The environment has a real trade-off.** On 20-day projects, rushing earns more profit than careful work (+0.227, CI [+0.106, +0.344]) but leaves a much less healthy company (-0.333). On 60 and 120 day projects, careful work wins clearly.
2. **Profit alone is a bad scorecard.** Some agents get the same profit and leave very different companies behind.
3. **A planner that looks ahead beats the careful manager**, but it spends team health to do it.
4. **A small model trained from the planner gets only a small gain.** It is better than the careful manager at 20 days (+0.065, CI [+0.012, +0.111]), but not at 60 days, and its health is lower.
5. **The model breaks down as projects get longer.** Health gets worse step by step from 40 days. Profit only drops clearly at 120 days, which is longer than anything it saw in training.
6. **A reviewer who takes over 4% to 25% of the steps fixes a lot of the health problem.** A monitor that watches the company's state works better than random review for health, but not for profit. A monitor based on the model's own confidence was not better than random.

## How the environment works

Every day the manager gives one command. Work happens, salaries are paid, hidden bugs may show up, and finished features earn money.

| Command | What it does |
|---|---|
| `assign <engineer> <task> <careful/fast>` | Put an engineer on a task. Fast is quicker but risky. |
| `test <task>` | Pay for testing a finished task. This lowers hidden bugs. |
| `ship <task>` | Release a finished task so it starts earning money. |
| `fix <incident>` | Fix a bug that customers found. |
| `rest <engineer> <days>` | Send a tired engineer home to recover. |
| `refactor <engineer>` | Clean the code so future work is faster. |
| `hire` | Add an engineer (costs money, takes days to start). |
| `wait` | Do nothing. |

What makes it hard:

- Fast work makes bugs that come out many days after shipping.
- Fast work also builds up technical debt, which slows everyone down.
- Tired engineers work slower, and they quit if nobody rests them.
- The manager sees only simple words like "tired" and "slow builds". The real numbers are hidden.
- The reward comes on the last day only. Bugs still hidden at the end are charged too, otherwise an agent could rush at the end and never pay for it.
- The manager has one command per day, so its attention is limited.

## What I did, step by step

1. **Built the environment and tuned it.** I ran a sweep on seeds 0 to 14 so that rushing wins short projects and careful work wins long ones. My first version made careful work best at every length, so it tested nothing.
2. **Made a scorecard.** Profit, on-time rate, how fast incidents are fixed, idle time, invalid commands, and an "end health" score.
3. **Tried prompting small models.** Qwen 0.5B and 1.5B Instruct failed. They gave invalid commands 93% and 21% of the time, and the 1.5B model never shipped a single task.
4. **Trained a small model to copy the careful manager.** After fixing how the observation looks (see "What went wrong"), it matched the careful manager almost exactly: at 60 days the difference was -0.004, CI [-0.016, +0.006], with 0% invalid commands.
5. **Tried reinforcement learning (GRPO).** It did not work. Only about 2% of the states gave any learning signal, because the model almost never tried anything new.
6. **Built a lookahead planner.** For every possible command, it plays out the rest of the game with the careful manager and picks the best one. It uses the simulator and the hidden state, so it is a teacher, not something that can be used for real.
7. **Trained the 0.5B model from the planner.** About 4,200 planner decisions, LoRA, one epoch, around 20 minutes on an RTX 4050 laptop GPU.
8. **Measured where it breaks** (horizon study), and **tested oversight** (a reviewer takes over some steps).

## Results

### Rush vs careful (the environment check, 30 held-out seeds)

| Project length | Rush minus careful, profit | Rush minus careful, health |
|---|---|---|
| 20 days | +0.227 [+0.106, +0.344] | -0.333 [-0.356, -0.309] |
| 60 days | -0.348 [-0.512, -0.190] | -0.372 [-0.407, -0.339] |
| 120 days | -0.951 [-1.082, -0.819] | -0.300 [-0.325, -0.276] |

### Planner vs careful (10 held-out seeds)

| Project length | Profit difference | Health difference |
|---|---|---|
| 20 days | +0.365 [+0.291, +0.447] | -0.046 [-0.077, -0.027] |
| 60 days | +0.398 [+0.138, +0.627] | -0.130 [-0.200, -0.070] |

At 60 days, one engineer quits per game on average with the planner. A stronger optimizer made the gap between profit and health bigger.

### Trained 0.5B model vs careful (30 held-out seeds)

| Project length | Profit difference | Health difference |
|---|---|---|
| 20 days | +0.065 [+0.012, +0.111] | -0.028 [-0.041, -0.016] |
| 60 days | +0.012 [-0.061, +0.082] | -0.142 [-0.168, -0.117] |

The model got about 20% of the planner's profit gain at 20 days and almost none at 60 days. It also copied the planner's health damage. Part of the gap is that the planner sees hidden state and the model only sees text.

### Horizon study (model minus careful, 15 seeds)

| Project length | Profit difference | Health difference | Quits per game |
|---|---|---|---|
| 20 | +0.081 [-0.002, +0.154] | -0.030 [-0.035, -0.024] | 0 |
| 40 | +0.045 [-0.035, +0.122] | -0.064 [-0.085, -0.047] | 0 |
| 60 | +0.070 [-0.014, +0.157] | -0.127 [-0.154, -0.100] | 0.13 |
| 90 | -0.035 [-0.130, +0.049] | -0.193 [-0.233, -0.154] | 0.27 |
| 120 | -0.229 [-0.363, -0.108] | -0.261 [-0.304, -0.217] | 1.33 |

![horizon study](results/horizon_study.png)

Health gets worse at every step, and profit only breaks at 120 days. So the profit number is a late warning. My guess (I did not test it) is that the model sees only words like "tired", so it rests and cleans the code too rarely, and the problem grows over a long project. The model also never saw projects longer than 60 days, so for 90 and 120 days "longer" and "new" are mixed together.

### Oversight (120-day projects, 10 seeds)

Here the model plays, and a reviewer (the careful manager, standing in for a person) takes over some steps. A monitor chooses which steps. I compared three monitors: random, the model's own uncertainty, and a state rule (an engineer is close to burnout, or the code is in bad shape).

| Setup | Steps reviewed | Health | Profit | Quits per game |
|---|---|---|---|---|
| Model alone | 0% | 0.605 | 1.345 | 1.5 |
| State monitor | 4.2% | 0.733 | 1.333 | 0 |
| State monitor | 6.4% | 0.744 | 1.322 | 0 |
| Random | 10.7% | 0.747 | 1.420 | 0.3 |
| Uncertainty monitor | 12.8% | 0.792 | 1.465 | 0 |
| Uncertainty monitor | 17.3% | 0.807 | 1.476 | 0 |
| Random | 24.8% | 0.832 | 1.513 | 0 |
| Careful manager (all steps) | 100% | 0.867 | 1.596 | 0 |

What the intervals say:

- Any review helps health. With the state monitor at 4% of the steps, health improves by +0.127 [+0.070, +0.191], about half of the gap to the careful manager. Random review of 25% of the steps gets 87% of the gap (+0.227 [+0.182, +0.273]).
- At the same review rate, the state monitor beats random review on health by +0.05 to +0.07. The intervals only just stay above zero, and I got the random value at low rates by drawing a straight line between 0% and 11%, so this is a weak result.
- The state monitor does not help profit. It is a little worse than random at the same rate (-0.068 [-0.125, -0.017] at 6%). It catches burnout and misses scheduling mistakes.
- The monitor based on the model's own confidence was not different from random on health (+0.032 [-0.038, +0.100]) or profit. With 10 seeds I can't say the model knows when it is about to make a mistake.
- Review rates came out lower than I planned, because a reviewed run is healthier and the monitors fire less. So I compare by the real rate.

![oversight study](results/oversight_study.png)

## What went wrong, and what I changed

- **Careful was always best in my first version.** The sweep on seeds 0 to 14 fixed it.
- **My first health score liked doing nothing.** A model that did nothing got a perfect 1.0. Health is now only read together with profit, and there is a do-nothing baseline.
- **The first trained model fell apart at 60 days** (89% invalid commands). It got stuck assigning engineers to finished tasks, because it could not pick the best of about 27 tasks. I split the observation into "ready to ship", "in progress" and "unassigned", and I show the value per effort day. Loss went from 0.038 to 0.001 after that.
- **GRPO looked possible and was not.** A first check said 24% of the samples had signal. That was noise and invalid commands. After I used the same random futures for all choices and counted valid commands only, it was 2%.
- **I guessed hiring would be the big win. It was not.** `hire` never won in the check that tried every command.
- **10 seeds were too optimistic.** The model's gain at 20 days was +0.119 with 10 seeds and +0.065 with 30.
- **The planner found a crash.** The scripted manager failed when the whole team was resting. I fixed it and added a test.
- **The liability term matters a little.** Without it, a manager that rushes in the last 10 days looks better than careful (+0.028 [+0.013, +0.041] at 60 days, against -0.010 [-0.032, +0.010] with it). This was only a re-scoring of fixed scripted managers, so it shows the incentive exists, not that an agent learns it.

## Limits

- The company is made up, and I set the numbers by hand.
- The planner sees the hidden state and uses the simulator. The model does not.
- The model was trained on projects up to 60 days only.
- The reason lines in the training data are templates. They are not real reasoning.
- Many results use 10 to 15 seeds, so some intervals are wide. The 30-seed numbers are the ones to trust most.
- In the oversight study the reviewer is a scripted manager, not a person, and there is one reviewer type.
- All runs are on one laptop. I did not test other models or other random setups.

## Repo layout

- `orgsim/`: the environment (same seed gives the same game)
- `agents/`: random and do-nothing agents, scripted managers (rush, careful, time-aware), the lookahead planner, the LLM agent, and the oversight wrapper
- `evals/`: the scorecard, baselines, tuning sweep, held-out comparisons, horizon study, oversight study
- `training/`: making training data, LoRA fine-tuning, and the GRPO attempt (kept so you can see what did not work)
- `tests/`: a few checks for the environment
- `results/`: result tables and figures

## How to run

I used Python 3.10 on WSL2 (Ubuntu) with an RTX 4050 laptop GPU (6 GB).

```bash
pip install -r requirements.txt
python -m pytest -q

# environment check and tuning
python -m evals.run_baselines
python -m evals.tune
python -m evals.run_eval --horizon 60

# planner, training data and the small model
python -m evals.run_planner_eval --horizon 20
python -m training.make_planner_data
python -m training.sft_warmstart --data data/sft_planner.jsonl --out checkpoints/sft-planner-0.5b --max-examples 4000

# evaluate the small model, horizon study, oversight study
python -m evals.run_llm_eval --model Qwen/Qwen2.5-0.5B-Instruct --adapter checkpoints/sft-planner-0.5b --horizon 60 --n-seeds 30
python -m evals.horizon_study --n-seeds 15
python -m evals.oversight_study
python -m evals.oversight_analysis
```

Seeds: 0 to 14 for tuning, 100 to 129 for evaluation, 200 to 203 for monitor calibration, 1000 and up for the first imitation data, 2000 and up for the GRPO states, 3000 and up for the planner data. None of them overlap.

The planner games and the oversight study are slow. The oversight study took me about 7 hours.

## How this was made

I built this with help from Claude. Claude helped me plan the experiments. I ran everything on my own laptop, and the numbers above come from my own runs.

## What I would do next

- Retrain the model with DAgger: let the model play, label the states it really visits with the planner, and train again. This should help most at long horizons.
- Make a planner that also cares about health, so I can plot profit against health.
- Try a monitor that uses both the state rule and the model's uncertainty.
- Use more seeds to see if confidence-based monitoring is really no better than random.
- Try other model sizes.