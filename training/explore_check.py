import argparse
import json

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from agents.llm_agent import extract_command, trim_reply
from training.rl_common import INVALID_PENALTY, rollout_value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/sft-0.5b")
    parser.add_argument("--n-states", type=int, default=100)
    parser.add_argument("--group", type=int, default=8)
    args = parser.parse_args()

    rows = load_dataset("json", data_files="data/rl_states.jsonl", split="train")
    rows = rows.shuffle(seed=0).select(range(args.n_states))

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, args.adapter).eval()

    for temperature in (1.0, 1.3, 1.6):
        different_text = reward_spread = invalid_total = 0
        for row in rows:
            prompt = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=temperature,
                    num_return_sequences=args.group,
                    max_new_tokens=64,
                    pad_token_id=tok.eos_token_id,
                )
            texts = tok.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            commands = [extract_command(trim_reply(t)) for t in texts]
            results = [
                rollout_value(row["seed"], row["horizon"], json.loads(row["past"]), c)
                for c in commands
            ]
            values = [v - (INVALID_PENALTY if bad else 0.0) for v, bad in results]

            different_text += len(set(commands)) > 1
            reward_spread += max(values) - min(values) > 1e-6
            invalid_total += sum(bad for _, bad in results) / len(results)

        n = len(rows)
        print(
            f"T={temperature}: groups with different commands {different_text / n:.0%}, "
            f"groups with reward spread {reward_spread / n:.0%}, invalid commands {invalid_total / n:.0%}"
        )


if __name__ == "__main__":
    main()