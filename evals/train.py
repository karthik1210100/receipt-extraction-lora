"""Train one LoRA adapter.

    python -m evals.train all                       the adapter that ships
    python -m evals.train n100 --examples 100       one point of the label curve

Every run takes the same number of steps, so a smaller set is seen more often, not trained less.
"""
import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass

import torch
from peft import LoraConfig, get_peft_model
from torch.nn.functional import cross_entropy
from torch.utils.checkpoint import checkpoint

from evals.store import ROOT, load_receipts, training_set
from slotfill.model import BASE, REVISION, load_base, load_tokenizer
from slotfill.prompt import messages
from slotfill.schema import dump


@dataclass
class Settings:
    examples: int | None = None
    rank: int = 16
    alpha: int = 32
    learning_rate: float = 2e-4
    steps: int = 200
    batch: int = 8
    seed: int = 0
    leaky: bool = False


def encode(tokenizer, row: dict) -> tuple[list[int], int]:
    """Token ids of prompt and answer, and how many of them are the prompt."""
    prompt = tokenizer.apply_chat_template(messages(row["text"]), tokenize=False, add_generation_prompt=True)
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    return ids + tokenizer(dump(row["label"]) + tokenizer.eos_token, add_special_tokens=False).input_ids, len(ids)


def batches(examples: list, size: int, steps: int, seed: int):
    """Shuffled batches, pass after pass, until `steps` have been given out."""
    pick = random.Random(seed)
    queue = []
    for _ in range(steps):
        while len(queue) < size:
            queue += pick.sample(examples, len(examples))
        yield queue[:size]
        queue = queue[size:]


def pieces(batch: list, budget: int = 2048) -> list[list]:
    """Split a batch so no piece holds more than `budget` tokens, padding included. Long receipts go alone."""
    out = []
    for ids, prompt in sorted(batch, key=lambda example: -len(example[0])):
        if out and (len(out[-1]) + 1) * len(out[-1][0][0]) <= budget:
            out[-1].append((ids, prompt))
        else:
            out.append([(ids, prompt)])
    return out


def collate(batch: list, pad: int) -> dict:
    longest = math.ceil(max(len(ids) for ids, _ in batch) / 64) * 64  # few lengths: the GPU code is compiled once for each
    rows = [(ids + [pad] * (longest - len(ids)), [-100] * prompt + ids[prompt:] + [-100] * (longest - len(ids)),
             [1] * len(ids) + [0] * (longest - len(ids))) for ids, prompt in batch]
    return {name: torch.tensor(column, device="cuda") for name, column in zip(("input_ids", "labels", "attention_mask"), zip(*rows))}


def answer_loss(model, batch: dict) -> torch.Tensor:
    """Summed loss over the answer tokens only.

    The vocabulary has 248,000 entries, so scores for every position would not fit on a 6 GB card.
    They are made for the answer alone, 256 positions at a time, and made again on the way back.
    """
    labels = batch.pop("labels")[:, 1:]
    hidden = model.model(**batch).last_hidden_state[:, :-1]
    wanted = labels != -100
    hidden, labels = hidden[wanted], labels[wanted]

    def part(some, targets):
        return cross_entropy(model.lm_head(some).float(), targets, reduction="sum")

    parts = zip(hidden.split(256), labels.split(256))
    return sum(checkpoint(part, some, targets, use_reentrant=False) for some, targets in parts)


def train(settings: Settings, out):
    torch.manual_seed(settings.seed)
    tokenizer, model = load_tokenizer(), load_base()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=settings.rank, lora_alpha=settings.alpha, target_modules="all-linear", task_type="CAUSAL_LM"))
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=settings.learning_rate, weight_decay=0.01)
    warmup = max(1, settings.steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(
        (step + 1) / warmup, 0.5 * (1 + math.cos(math.pi * step / settings.steps))))
    rows = training_set(load_receipts(), settings.examples, settings.leaky)
    examples = [encode(tokenizer, row) for row in rows]
    start, losses = time.time(), []
    model.train()
    for step, batch in enumerate(batches(examples, settings.batch, settings.steps, settings.seed), 1):
        # Pieces of one batch add up to the same gradient as the whole batch, in less GPU memory.
        answer_tokens, loss = sum(len(ids) - prompt for ids, prompt in batch), 0.0
        for piece in pieces(batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                part = answer_loss(model.get_base_model(), collate(piece, tokenizer.pad_token_id)) / answer_tokens
            part.backward()
            loss += part.item()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        losses.append(loss)
        if step % 25 == 0:
            print(f"step {step}  loss {sum(losses[-25:]) / 25:.4f}  {time.time() - start:.0f}s", flush=True)
    for weight in weights:
        weight.data = weight.data.to(torch.bfloat16)  # the base model's own precision, and half the file
    model.save_pretrained(out)
    (out / "training.json").write_text(json.dumps({
        "base": BASE, "revision": REVISION, **asdict(settings), "examples": len(rows), "passes": round(settings.steps * settings.batch / len(rows), 1),
        "trained_parameters": sum(p.numel() for p in weights), "minutes": round((time.time() - start) / 60, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "last_loss": round(sum(losses[-25:]) / len(losses[-25:]), 4),
    }, indent=1) + "\n")


def main():
    args = argparse.ArgumentParser()
    args.add_argument("name", help="saved in runs/<name>")
    args.add_argument("--leaky", action="store_true")
    for name, kind in (("examples", int), ("rank", int), ("alpha", int), ("learning-rate", float), ("steps", int), ("seed", int)):
        args.add_argument(f"--{name}", type=kind, default=getattr(Settings, name.replace("-", "_")))
    chosen = vars(args.parse_args())
    out = ROOT / "runs" / chosen.pop("name")
    out.mkdir(parents=True, exist_ok=True)
    train(Settings(**chosen), out)


if __name__ == "__main__":
    main()
