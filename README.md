# Receipt Extraction LoRA

When does a small tuned model beat a good prompt? One task, measured both ways on the same 200 real receipts.

A company reads tens of thousands of receipts or invoices a month into its books. A large model does it from
a prompt. A small model can be trained to do the same on one cheap graphics card. This project trains the
small one, gives the large ones a fair prompt, and follows a rule written down before the test.

**[Try the demo](https://karthik1210100.github.io/receipt-extraction-lora/)**: pick a receipt and see what each
model read, with the mistakes corrected in blue.

![The demo: a receipt, and the record one model made from it with wrong values corrected](docs/demo.png)

## How it works

1. **The text of a receipt goes in, one strict record comes out:** items, subtotal, discount, service, tax and
   total, as whole rupiah. An answer fits the schema or it counts as nothing.
2. **The small model** is Qwen3.5 0.8B with a LoRA adapter, trained on a 6 GB laptop GPU with 662 receipts labelled by people.
3. **The large models** are Claude Haiku 5.5 and Claude Sonnet 5.5, with all the rules and four examples. Their prompt
   was tuned on the same 80 receipts that chose the adapter's settings.
4. **Code has the last word.** It adds up the lines and the totals, and what does not fit goes to a person.

## Results

The tuned model kept to the schema on every receipt, with or without help, and read the totals as well as
either Claude model. On line items it tied with Haiku, and Sonnet beat both of them clearly. At 40,000 receipts a
month one always-on GPU costs about as much as Sonnet and far more than Haiku. So the rule written before the
test says: ship the prompt, and use Sonnet.

The small model is fast enough. Served by vLLM on a laptop GPU, it answered quicker than either Claude model.
Rented only for a nightly batch, the same GPU would cost a fraction of Haiku. That is the case where tuning pays.

<!-- results -->
<!-- /results -->

**Read these numbers with care.**

- 200 receipts can show a gap of several points. They cannot settle one of a point or two: look at the intervals
  in [all results](docs/RESULTS.md) before reading anything into a small gap.
- Some labels are wrong, and they stayed wrong. [How the labels were made](docs/LABELS.md) lists what is known.
  A tuned model can learn the labellers' habits, which a prompt cannot.
- CORD's text was corrected by people. Text from a real OCR program is worse, and every system loses some
  accuracy on it.
- The tuned model has seen other receipts from many of the same shops. On the held-out receipts with no
  near-copy in training it is a little behind Haiku, not level with it.
- Haiku's prompt was tuned on its mistakes on the 80 development receipts. Its line-item score fell much
  more from those to the held-out ones than the tuned model's or Sonnet's did. Tuning a prompt on a small
  set flatters it the same way as tuning a model.
- CORD is public, so Qwen and Claude may have seen these receipts while they were made.
- The small model's time is from a laptop GPU next to the caller. Claude's time is the API time for each
  request, network included. Prices are list prices on 12 December 2026.

## What still goes wrong

- **The small model reads extra lines as items.** A modifier like "- Sedang" (medium), a count like "2 QT", or a
  tax base like "DPP" becomes an item with a price. Claude makes this mistake less often.
- **Long names that run over two lines.** Every system sometimes joins the second line to the wrong item, or
  keeps a product code that the labellers left out.
- **Receipts that do not add up.** About one label in fifteen fails the import check itself, so a correct
  reading of a wrong receipt is still sent to a person. That is the safe way round.

## What I learned building it

The first speed test gave nonsense: every answer ran to the length limit. The model's own config names a
different end token from the chat format it was trained on, so it never stopped. One line fixed it. Only the
timing showed it.

CORD also had copies of 45 of its 200 test receipts in its training split. Training on them would have
flattered the small model on exactly those receipts, so they were removed from training first. A second
adapter trained with them left in shows the difference.

## Run it

Scoring the saved answers needs Python 3.12 or later and nothing else. No GPU, no model, no network.

```bash
pip install pytest
python -m pytest                  # tests
python -m evals.report            # recomputes every number above and compares it with this page
python -m web.build               # builds the demo into dist/
```

With an NVIDIA GPU of 6 GB:

```bash
pip install -r requirements.txt
python -m slotfill.serve          # loads the model and the adapter from this repository
curl --data-binary $'1 ES TEH  5,000\nTOTAL  5,000' http://127.0.0.1:8321/extract
```

Faster, through vLLM. It needs its own environment, because it pins another version of torch:

```bash
python -m venv .venv-vllm && .venv-vllm/bin/pip install vllm==0.35.0
.venv-vllm/bin/vllm serve Qwen/Qwen3.5-0.8B --port 8458 --language-model-only --enable-lora \
  --max-lora-rank 32 --lora-modules tuned=adapter --max-model-len 4096 --max-num-seqs 8 \
  --gpu-memory-utilization 0.85 --dtype bfloat16 --revision 2fc06364715b967f1860aea9cf38778875588b17
python -m slotfill.serve --vllm http://127.0.0.1:8458
```

To repeat the whole experiment: `evals.fetch`, `evals.build`, `evals.train`, `evals.predict`, `evals.claude` and
`evals.latency`, each with `python -m`. The header of each file shows its options.

## How the code is arranged

| Folder | Job |
|---|---|
| `slotfill` | The product: schema, label rules, prompts, the model, the import check, the server |
| `evals` | The experiment: data, training, both kinds of model run, costs, and the report |
| `data` | The 1,000 receipts as text, label and split |
| `adapter` | The trained adapter and its model card |
| `web` | The demo page |

The [design document](docs/DESIGN.md) has the pass marks, the choices and the known gaps.
[How the labels were made](docs/LABELS.md) covers the data.

## Sources

[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) by Clova AI, CC BY 4.0: the receipts and their
labels, reshaped here · [Qwen3.5 0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), Apache 2.0 ·
[Claude prices](https://platform.claude.com/docs/en/about-claude/pricing) and
[RunPod prices](https://www.runpod.io/pricing), read on 12 December 2026

Project brief from [baswe.ai](https://baswe.ai). Built with AI coding tools. MIT licence, except the data (CC BY 4.0).
