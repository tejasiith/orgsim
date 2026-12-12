import argparse
import json
from statistics import mean

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sft.jsonl")
    parser.add_argument("--limit", type=int, default=1536)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    lengths = []
    with open(args.data) as f:
        for line in f:
            ex = json.loads(line)
            text = tok.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False)
            lengths.append(len(tok(text).input_ids))

    too_long = sum(n > args.limit for n in lengths)
    print(f"examples: {len(lengths)}")
    print(f"mean length: {mean(lengths):.0f}, max length: {max(lengths)}")
    print(f"longer than {args.limit}: {too_long} ({too_long / len(lengths):.1%})")


if __name__ == "__main__":
    main()