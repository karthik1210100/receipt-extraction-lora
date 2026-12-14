"""The small model: load it with or without the adapter, and turn receipts into answers."""
import time
from pathlib import Path

import torch
import xgrammar
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from xgrammar.contrib.hf import LogitsProcessor

from slotfill.prompt import messages
from slotfill.schema import SCHEMA

BASE = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
ADAPTER = Path(__file__).parent.parent / "adapter"


def load_tokenizer():
    return AutoTokenizer.from_pretrained(BASE, revision=REVISION, padding_side="left")


def load_base():
    # use_kernels=False: never download code from the Hub at load time. The layers are plain PyTorch, or
    # flash-linear-attention if it is installed.
    return AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}, use_kernels=False)


class Extractor:
    """Answers receipts with the base model, or with the base model and an adapter merged into it."""

    def __init__(self, adapter: Path | None = None, system: str | None = None):
        self.tokenizer = load_tokenizer()
        model = load_base()
        self.model = (PeftModel.from_pretrained(model, adapter).merge_and_unload() if adapter else model).eval()
        self.system = system
        info = xgrammar.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=model.config.get_text_config().vocab_size)
        self.grammar = xgrammar.GrammarCompiler(info).compile_json_schema(SCHEMA, any_whitespace=False, separators=(",", ":"))

    @torch.inference_mode()
    def answer(self, texts: list[str], enforce: bool, limit: int = 1024) -> list[dict]:
        """One answer per receipt, always the most likely tokens. `enforce` allows only tokens that fit the schema.

        The longest label in the data is 701 tokens, so an answer cut off at `limit` was going wrong anyway.
        """
        start = time.perf_counter()
        prompts = [self.tokenizer.apply_chat_template(messages(text, self.system), tokenize=False, add_generation_prompt=True) for text in texts]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        output = self.model.generate(
            **batch, max_new_tokens=limit, do_sample=False, pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,  # the model's own config names another token, and would run on
            logits_processor=[LogitsProcessor(self.grammar)] if enforce else None,
        )
        seconds = time.perf_counter() - start
        replies = output[:, batch.input_ids.shape[1]:]
        return [{
            "output": self.tokenizer.decode(reply, skip_special_tokens=True).strip(),
            "input_tokens": int(mask.sum()),
            "output_tokens": int((reply != self.tokenizer.pad_token_id).sum()),
            "seconds": round(seconds, 3),
        } for reply, mask in zip(replies, batch.attention_mask)]
