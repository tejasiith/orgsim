import numpy as np
import pandas as pd

from evals.run_eval import paired_ci

df = pd.read_csv("results/oversight_raw.csv")
seeds = sorted(df.seed.unique())


def values(label, metric):
    part = df[df.label == label].set_index("seed").loc[seeds]
    return part[metric].to_numpy()


def mean_rate(label):
    return df[df.label == label].review_rate.mean()


def table(metric, labels, random_labels, xs):
    student, careful = values("student", metric), values("careful", metric)
    curve = np.vstack([student] + [values(l, metric) for l in random_labels])
    rows = []
    for label in labels:
        mine = values(label, metric)
        gain, lo, hi = paired_ci(mine, student)
        recovered = (mine.mean() - student.mean()) / (careful.mean() - student.mean())
        row = {
            "config": label,
            "review_rate": f"{mean_rate(label):.3f}",
            "vs_student": f"{gain:+.3f} [{lo:+.3f}, {hi:+.3f}]",
            "gap_recovered": f"{recovered:.0%}",
            "vs_random_same_rate": "-",
        }
        if not label.startswith("random@"):
            rate = mean_rate(label)
            expected = np.array([np.interp(rate, xs, curve[:, i]) for i in range(curve.shape[1])])
            excess, lo, hi = paired_ci(mine, expected)
            row["vs_random_same_rate"] = f"{excess:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    labels = [l for l in df.label.unique() if l not in ("student", "careful")]
    labels.sort(key=lambda l: (l.split("@")[0], mean_rate(l)))
    random_labels = sorted((l for l in labels if l.startswith("random@")), key=mean_rate)
    xs = [0.0] + [mean_rate(l) for l in random_labels]

    pd.set_option("display.width", 200)
    for metric in ("end_health", "outcome"):
        print(f"\n{metric} (10 seeds, paired 95% CI)\n")
        print(table(metric, labels, random_labels, xs).to_string(index=False))


if __name__ == "__main__":
    main()