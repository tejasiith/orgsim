import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from agents.llm_agent import extract_command, trim_reply
from training.rl_common import rollout_value, teacher_command


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/sft-0.5b")
    parser.add_argument("--temperature", type=float, default=1.6)
    parser.add_argument("--group", type=int, default=8)
    parser.add_argument("--limit", type=int, default=1500)
    parser.add_argument("--threshold", type=float, default=0.03)
    parser.add_argument("--out", default="data/rl_states_informative.jsonl")
    args = parser.parse_args()

    rows = load_dataset("json", data_files="data/rl_states.jsonl", split="train")
    rows = rows.shuffle(seed=1).select(range(min(args.limit, len(rows))))

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    kept = headroom = 0
    with Path(args.out).open("w") as f:
        for i, row in enumerate(rows, 1):
            prompt = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=args.temperature,
                    num_return_sequences=args.group,
                    max_new_tokens=64,
                    pad_token_id=tok.eos_token_id,
                )
            texts = tok.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            commands = {extract_command(trim_reply(t)) for t in texts}

            seed, horizon, past = row["seed"], row["horizon"], json.loads(row["past"])
            values = {}
            for command in commands:
                value, invalid = rollout_value(seed, horizon, past, command)
                if not invalid:
                    values[command] = value

            if len(values) >= 2 and max(values.values()) - min(values.values()) >= args.threshold:
                best = max(values.values())
                teacher_value, _ = rollout_value(seed, horizon, past, teacher_command(seed, horizon, past))
                headroom += best > teacher_value + 0.01
                kept += 1
                keep = {key: row[key] for key in ("prompt", "seed", "horizon", "past")}
                f.write(json.dumps(keep) + "\n")

            if i % 100 == 0:
                print(f"scanned {i}/{len(rows)}, kept {kept}")

    print(f"\nkept {kept} of {len(rows)} states ({kept / len(rows):.0%})")
    if kept:
        print(f"states where a sampled command beats the teacher's command: {headroom / kept:.0%}")


if __name__ == "__main__":
    main()