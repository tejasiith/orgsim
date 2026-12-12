import argparse

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from training.rl_common import make_reward_fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", default="checkpoints/sft-0.5b")
    parser.add_argument("--data", default="data/rl_states_informative.jsonl")
    parser.add_argument("--out", default="checkpoints/grpo-0.5b")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=1.6)
    parser.add_argument("--no-liability", action="store_true")
    args = parser.parse_args()

    data = load_dataset("json", data_files=args.data, split="train").shuffle(seed=0)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)

    config = GRPOConfig(
        output_dir=args.out,
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_generations=8,
        max_completion_length=64,
        temperature=args.temperature,
        beta=0.0,
        max_steps=args.steps,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=make_reward_fn(charge_latent_bugs=not args.no_liability),
        args=config,
        train_dataset=data,
        processing_class=tok,
    )
    trainer.train()
    trainer.save_model(args.out)
    print(f"saved adapter to {args.out}")


if __name__ == "__main__":
    main()