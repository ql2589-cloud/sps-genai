"""GPT-2 QA inference and REINFORCE post-training helpers.

Module 9 supplies a Hugging Face GPT-2 causal LM fine-tuned on SQuAD.
Module 11 supplies the REINFORCE/policy-gradient update. This module applies
that update to GPT-2 response tokens; it does not substitute Module 11's toy
feed-forward model for the Module 9 language model.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parent.parent
RL_CHECKPOINT = BASE_DIR / "checkpoints" / "gpt2-rl-format"
# Module 9 calls save_pretrained("gpt2-squad"), so its output sits at the
# project root unless the notebook's working directory is changed.
SFT_CHECKPOINT = BASE_DIR / "gpt2-squad"
HF_BASE_MODEL = "openai-community/gpt2"

FORMAT_PREFIX = "That is a great question."
FORMAT_SUFFIX = "Let me know if you have any other questions."


def model_source() -> tuple[str, str]:
    """Return selected source and status; env can point at a mounted checkpoint."""
    configured = os.getenv("RL_MODEL_PATH")
    if configured:
        path = Path(configured).expanduser()
        if path.exists():
            return str(path), "configured_checkpoint"
        # A non-local identifier can be supplied directly through the env var.
        status = (
            "configured_hub_model"
            if "/" in configured and not configured.startswith((".", "/"))
            else "configured_checkpoint"
        )
        return configured, status
    if RL_CHECKPOINT.is_dir():
        return str(RL_CHECKPOINT), "reinforcement_learning_checkpoint"
    if SFT_CHECKPOINT.is_dir():
        return str(SFT_CHECKPOINT), "module_9_sft_checkpoint"
    return HF_BASE_MODEL, "base_model_fallback"


@lru_cache(maxsize=1)
def load_policy() -> tuple[Any, Any, str, str]:
    source, status = model_source()
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source)
    model.eval()
    return tokenizer, model, source, status


def make_prompt(context: str, question: str) -> str:
    return (
        f"Context: {context}\nQuestion: {question}\n"
        f"Give one concise answer and finish with {FORMAT_SUFFIX!r}.\n"
        f"Answer: {FORMAT_PREFIX} "
    )


@torch.inference_mode()
def generate_formatted_answer(
    context: str,
    question: str,
    max_new_tokens: int = 96,
) -> tuple[str, str]:
    tokenizer, model, source, status = load_policy()
    prompt = make_prompt(context, question)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.1,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id,
    )
    answer = tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    return f"{FORMAT_PREFIX} {answer}".strip(), status


def format_reward(text: str) -> float:
    """Give policy-gradient feedback for ending the seeded opening correctly."""
    words = re.findall(r"[a-z]+", text.lower())
    prefix_words = re.findall(r"[a-z]+", FORMAT_PREFIX.lower())
    suffix_words = re.findall(r"[a-z]+", FORMAT_SUFFIX.lower())

    prefix_matches = 0
    for actual, expected in zip(words, prefix_words):
        if actual != expected:
            break
        prefix_matches += 1

    suffix_matches = 0
    for actual, expected in zip(reversed(words), reversed(suffix_words)):
        if actual != expected:
            break
        suffix_matches += 1

    # Give partial credit for desired ending words wherever they occur; exact
    # tail matches receive the strongest signal and remain the target behavior.
    suffix_word_hits = sum(word in words for word in suffix_words)
    reward = 0.25 * prefix_matches / len(prefix_words)
    reward += 0.5 * suffix_word_hits / len(suffix_words)
    reward += 1.0 * suffix_matches / len(suffix_words)
    if suffix_matches == len(suffix_words):
        reward += 1.0
    if len(words) > 30:
        reward -= min(0.5, 0.01 * (len(words) - 30))
    return reward


def reinforce_loss(
    model: Any,
    tokenizer: Any,
    prompt: str,
    sampled_text: str,
    reward: float,
) -> torch.Tensor:
    """REINFORCE loss: -(return * sum log pi(a_t | s_t))."""
    prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=768)[
        "input_ids"
    ]
    completion_ids = tokenizer(
        sampled_text, return_tensors="pt", add_special_tokens=False
    )["input_ids"]
    if completion_ids.shape[1] == 0:
        # Keep a differentiable zero scalar for empty samples.
        return model.transformer.wte.weight.sum() * 0

    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    logits = model(input_ids=input_ids).logits
    prompt_len = prompt_ids.shape[1]
    completion_len = completion_ids.shape[1]
    # Causal logits at t predict token t+1. First completion token is predicted
    # by the final prompt position.
    token_logits = logits[:, prompt_len - 1 : prompt_len + completion_len - 1, :]
    targets = completion_ids
    token_log_probs = torch.log_softmax(token_logits, dim=-1).gather(
        -1, targets.unsqueeze(-1)
    )
    return -(float(reward) * token_log_probs.mean())
