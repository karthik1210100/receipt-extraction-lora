---
base_model: Qwen/Qwen3.5-0.8B
library_name: peft
license: apache-2.0
datasets: [naver-clova-ix/cord-v2]
language: [id, en]
---

# Receipt extraction adapter

A LoRA adapter that turns the text of one Indonesian till receipt into one strict JSON record: items,
subtotal, discount, service, tax and total, in whole rupiah.

<!-- results -->
<!-- /results -->

## Use it

`python -m slotfill.serve` in this repository loads it, forces the schema, and adds up every record before it
accepts one. Use the same one-line prompt (`slotfill/prompt.py`) and the same text layout (`slotfill/lines.py`).
The adapter has never seen any other.

## Do not use it for

- Anything that is not an Indonesian shop or restaurant receipt: other countries, invoices, several currencies,
  several pages. It was trained on nothing else and will still answer with confidence.
- Photos. The input is text that some other program has read.
- Posting to accounts without a check. It can leave out a line or copy a wrong number.

## Data and licence

Trained on CORD v2 (CC BY 4.0, Clova AI) as reshaped in this repository. [How the labels were
made](../docs/LABELS.md) lists their known errors. The base model and this adapter are under Apache 2.0.
