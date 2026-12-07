"""Run Module 9's GPT-2 full fine-tuning section (QUICK_RUN settings)."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


MODEL_ID = "openai-community/gpt2"
N_TRAIN = 200  # Module 9 notebook QUICK_RUN=True
MAX_LEN = 384
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
EPOCHS = 1
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "gpt2-squad"


def build_prompt(context: str, question: str) -> str:
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


def encode_row(tokenizer, row):
    prompt_ids = tokenizer(
        build_prompt(row["context"], row["question"]),
        add_special_tokens=False,
    )["input_ids"]
    answer_ids = tokenizer(
        " " + row["answers"]["text"][0], add_special_tokens=False
    )["input_ids"] + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(answer_ids) > MAX_LEN:
        return None
    return {
        "input_ids": prompt_ids + answer_ids,
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


def collate_batch(batch, pad_id: int):
    width = max(len(item["input_ids"]) for item in batch)
    input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, item in enumerate(batch):
        size = len(item["input_ids"])
        input_ids[i, :size] = torch.tensor(item["input_ids"])
        labels[i, :size] = torch.tensor(item["labels"])
        attention_mask[i, :size] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}; Module 9 QUICK_RUN uses {N_TRAIN} examples.")

    rows = load_dataset("rajpurkar/squad")["train"].shuffle(seed=42).select(
        range(N_TRAIN)
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = [encoded for row in rows if (encoded := encode_row(tokenizer, row))]
    print(f"Usable SQuAD examples after the {MAX_LEN}-token limit: {len(examples)}")

    loader = DataLoader(
        examples,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_token_id),
    )
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    total_steps = EPOCHS * len(loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.05 * total_steps), total_steps
    )

    model.train()
    for epoch in range(EPOCHS):
        progress = tqdm(loader, desc=f"GPT-2 full fine-tuning ({epoch + 1}/{EPOCHS})")
        for batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{loss.item():.4f}")

    model.eval()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved the Module 9 GPT-2 checkpoint to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
