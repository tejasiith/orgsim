import json
import sys
from collections import Counter
from pathlib import Path


def kind(command):
    parts = command.split()
    return parts[0].lower() if parts else "<empty>"


def main(pattern):
    files = sorted(Path("results/transcripts").glob(pattern))
    kinds, bad_kinds, bad_cmds = Counter(), Counter(), Counter()
    first_bad = []

    for path in files:
        steps = [json.loads(line) for line in path.open()]
        for s in steps:
            k = kind(s["command"])
            kinds[k] += 1
            if not s["valid"]:
                bad_kinds[k] += 1
                bad_cmds[s["command"]] += 1
        bad = next((s for s in steps if not s["valid"]), None)
        if bad:
            first_bad.append((path.name, bad))

    print(f"{len(files)} episodes")
    print("commands issued:", dict(kinds.most_common()))
    print("invalid by kind:", dict(bad_kinds.most_common()))

    print("\nmost common invalid commands:")
    for cmd, n in bad_cmds.most_common(10):
        print(f"  {n:4d}  {cmd}")

    print("\nfirst invalid step in the first episodes:")
    for name, s in first_bad[:3]:
        print(f"  {name}, day {s['day']}: {s['reply'].strip()!r}")
        print(f"    observation length: {len(s['observation'])} chars")


if __name__ == "__main__":
    main(sys.argv[1])