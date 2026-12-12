import argparse
import json
from collections import Counter

from datasets import load_dataset

from training.rl_common import replay, rollout_value, teacher_command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-states", type=int, default=100)
    parser.add_argument("--min-gain", type=float, default=0.01)
    args = parser.parse_args()

    rows = load_dataset("json", data_files="data/rl_states.jsonl", split="train")
    rows = rows.shuffle(seed=2).select(range(args.n_states))

    gains, winners, results = [], Counter(), []
    by_horizon = {}

    for i, row in enumerate(rows, 1):
        seed, horizon, past = row["seed"], row["horizon"], json.loads(row["past"])
        env = replay(seed, horizon, past)
        teacher = teacher_command(seed, horizon, past)

        candidates = set(env.legal_actions()) | {teacher}
        scores = {c: rollout_value(seed, horizon, past, c)[0] for c in candidates}
        best = max(scores, key=scores.get)
        gain = scores[best] - scores[teacher]

        gains.append(gain)
        hits = by_horizon.setdefault(horizon, [0, 0])
        hits[1] += 1
        if gain > args.min_gain:
            hits[0] += 1
            winners[best.split()[0]] += 1
            results.append((gain, horizon, len(past), teacher, best))

        if i % 20 == 0:
            print(f"checked {i}/{len(rows)}")

    improved = sum(g > args.min_gain for g in gains)
    print(f"\nstates where some command beats the teacher by more than {args.min_gain}: {improved}/{len(gains)}")
    print(f"mean gain over all states: {sum(gains) / len(gains):+.3f}")
    print("winning command types:", dict(winners.most_common()))
    for horizon, (hit, total) in sorted(by_horizon.items()):
        print(f"  horizon {horizon}: {hit}/{total} states improvable")

    print("\nlargest gains (gain, horizon, day, teacher command -> better command):")
    for gain, horizon, day, teacher, best in sorted(results, reverse=True)[:6]:
        print(f"  {gain:+.3f}  h{horizon} day {day}: {teacher}  ->  {best}")


if __name__ == "__main__":
    main()