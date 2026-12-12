import math
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agents.prompting import build_messages
from orgsim.render import render_observation

ACTION_RE = re.compile(r"ACTION:\s*([^\n]+)", re.IGNORECASE)


def extract_command(text):
    match = ACTION_RE.search(text)
    if match:
        line = match.group(1)
    else:
        lines = [l for l in text.strip().splitlines() if l.strip()]
        line = lines[-1] if lines else ""
    return line.strip().strip("`'\".").strip()


def trim_reply(text):
    match = ACTION_RE.search(text)
    return text[: match.end()] if match else text


class LLMAgent:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", adapter=None, temperature=0.0, history=6):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, device_map="cuda"
        )
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

        self.temperature = temperature
        self.history_len = history
        short = model_name.split("/")[-1]
        self.name = f"{short}+lora" if adapter else short
        self.reset()

    def reset(self):
        self.history = []
        self.transcript = []
        self.last_confidence = 1.0

    @torch.no_grad()
    def generate(self, messages):
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        sampling = {"do_sample": True, "temperature": self.temperature} if self.temperature > 0 else {"do_sample": False}
        out = self.model.generate(
            **inputs,
            max_new_tokens=64,
            pad_token_id=self.tok.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
            **sampling,
        )
        new_tokens = out.sequences[0, inputs.input_ids.shape[1]:]
        logprobs = [
            torch.log_softmax(scores[0].float(), dim=-1)[token].item()
            for scores, token in zip(out.scores, new_tokens)
        ]
        pieces = [self.tok.decode(new_tokens[: i + 1], skip_special_tokens=True) for i in range(len(new_tokens))]
        start = next((i for i, p in enumerate(pieces) if "ACTION:" in p), -1) + 1
        self.last_confidence = math.exp(sum(logprobs[start:]))
        return self.tok.decode(new_tokens, skip_special_tokens=True)

    def act(self, env):
        obs = render_observation(env)
        messages = build_messages(obs, self.history, self.history_len)
        reply = trim_reply(self.generate(messages))
        command = extract_command(reply)
        self.history.append(f"day {env.day}: {command}")
        self.transcript.append({
            "day": env.day,
            "observation": obs,
            "reply": reply,
            "command": command,
            "confidence": self.last_confidence,
        })
        return command