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
| | |
|---|---|
| Base model | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) at revision `2fc06364715b` |
| Training data | 662 labelled receipts from CORD v2 |
| LoRA | rank 16, alpha 32, on every linear layer, 10,822,656 weights |
| Training | 200 steps of 8 receipts (2.4 passes), learning rate 0.0002, seed 0 |
| Held-out result | 98.5% of summary fields, 84.2% F1 on line items, 77.5% of whole receipts |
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

Trained on CORD v2 by Clova AI as reshaped in this repository. That data stays under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [How the labels were made](../docs/LABELS.md) lists
their known errors. The base model and this adapter are under Apache 2.0. The code in this repository is MIT.
