"""Post-train the Module 9 GPT-2 QA model with Module 11 REINFORCE."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.rl_posttraining import (
    HF_BASE_MODEL,
    SFT_CHECKPOINT,
    answer_reward,
    make_prompt,
    reinforce_loss,
)


PROMPTS = [
    (
        "A triangle has three sides and three angles.",
        "How many sides does a triangle have?",
        "three",
    ),
    (
        "Water freezes at 0 degrees Celsius under standard conditions.",
        "At what temperature does water freeze in Celsius?",
        "0 degrees Celsius",
    ),
    (
        "The Earth orbits the Sun once each year.",
        "What does the Earth orbit?",
        "Sun",
    ),
    (
        "A week contains seven days.",
        "How many days are in a week?",
        "seven",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default=str(SFT_CHECKPOINT),
        help="Module 9 gpt2-squad checkpoint directory (required by default).",
    )
    parser.add_argument("--output-dir", default="checkpoints/gpt2-rl-format")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    source = args.model_path
    if not Path(source).is_dir() and source == str(SFT_CHECKPOINT):
        raise SystemExit(
            "Module 9 checkpoint not found at gpt2-squad/. "
            "Run the Module 9 Practical 2 GPT-2 SQuAD fine-tuning cells first, "
            "then retry. "
            f"For a base-model demo only, pass --model-path {HF_BASE_MODEL}."
        )

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    reward_sum = 0.0
    full_answer_matches = 0

    for step in range(1, args.steps + 1):
        context, question, expected_answer = random.choice(PROMPTS)
        prompt = make_prompt(context, question)
        encoded = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=768
        )
        # Sample an action sequence from the current policy without retaining
        # generation graphs, then recompute its log-probability for REINFORCE.
        with torch.no_grad():
            output = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        completion = tokenizer.decode(
            output[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        reward = answer_reward(completion, expected_answer)
        reward_sum += reward
        full_answer_matches += reward == 1.0
        loss = reinforce_loss(model, tokenizer, prompt, completion, reward)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % 10 == 0:
            print(
                f"step={step}/{args.steps} reward={reward:.2f} "
                f"loss={loss.item():.4f} completion={completion[:180]!r}"
            )

    output_dir = Path(args.output_dir)
    model.eval()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved RL policy to {output_dir.resolve()}")
    print("Reward: answer-token overlap with the known factual answer.")
    print(
        f"Mean sampled reward: {reward_sum / args.steps:.3f}; "
        f"full-answer matches: {full_answer_matches}/{args.steps}"
    )


if __name__ == "__main__":
    main()
