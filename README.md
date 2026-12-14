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
**200 held-out receipts, each system run once.**

| System | Valid | Summary fields | Line items (F1) | Whole receipt |
| --- | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5, prompted | 100.0% | 98.7% | 91.9% | 83.5% |
| Claude Haiku 5.5, prompted | 100.0% | 99.0% | 84.9% | 76.0% |
| Qwen3.5 0.8B, same prompt | 88.5% | 68.4% | 12.6% | 1.0% |
| The same, schema enforced | 96.5% | 74.9% | 13.3% | 1.0% |
| Qwen3.5 0.8B, tuned | 100.0% | 98.5% | 84.2% | 77.5% |
| The same, schema enforced | 100.0% | 98.5% | 84.2% | 77.5% |

A line item is right only when its name, quantity, unit price, discount and line price all match the label.
"Whole receipt" needs every item and every amount. Enforcing the schema cannot save an answer that never ends:
the untuned model repeated an item until the length limit on 7 receipts.

How far the tuned model, schema enforced, is ahead of each Claude model, with a 95% interval:

| Against | Summary fields | Line items (F1) | Whole receipt |
| --- | ---: | ---: | ---: |
| Claude Sonnet 5.5 | -0.2 points (-1.2 to +0.8) | -7.7 points (-13.4 to -2.4) | -6.0 points (-12.0 to +0.0) |
| Claude Haiku 5.5 | -0.5 points (-1.3 to +0.3) | -0.8 points (-5.9 to +3.9) | +1.5 points (-4.5 to +7.5) |

**The ship gates, set before the run.**

| Gate | Pass mark | Measured | Result |
| --- | --- | --- | --- |
| Schema | 99% valid when free, 100% when enforced | 100.0% free, 100.0% enforced | pass |
| Fields | At most 2 points behind the best prompted Claude | summary -0.5 points, line items -7.7 points | **fail** |
| Cost | Cheaper than the cheapest prompted Claude at 40,000 a month | $4.93 against $0.41 per 1,000 | **fail** |
| Speed | p95 no longer than the fastest prompted Claude | 3.4 s against 5.8 s | pass |
| Safe import | At most 2% of accepted records have a wrong total | 2 of 172 (1.2%) | pass |

**Ship the prompt, with Claude Sonnet 5.5.** The rule was fixed in advance: the adapter ships only if the first four gates all pass.

**Cost and time for one receipt.**

|  | Per 1,000 | 40,000 a month | p50 | p95 |
| --- | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5, prompted | $5.15 | $206.19 | 2.4 s | 5.8 s |
| Claude Haiku 5.5, prompted | $0.41 | $16.32 | 2.8 s | 7.1 s |
| Tuned model, own GPU always on | $4.93 | $197.10 | 1.3 s | 3.4 s |
| Tuned model, GPU rented only for a nightly batch | $0.02 | $0.85 | next morning | next morning |

The always-on GPU becomes cheaper than Sonnet above 38,237 receipts a month, and cheaper than Haiku above 483,147.

[All results](docs/RESULTS.md): how many labels it takes, what copied receipts would have done, text from a
real OCR program, and how good the import check is.
<!-- /results -->

**Read these numbers with care.**

- 200 receipts can show a gap of several points. They cannot settle one of a point or two: look at the intervals
  in [all results](docs/RESULTS.md) before reading anything into a small gap.
- Some labels are wrong, and they stayed wrong. [How the labels were made](docs/LABELS.md) lists what is known.
  A tuned model can learn the labellers' habits, which a prompt cannot.
- CORD's text was corrected by people. On text from a real OCR program, both Haiku and the tuned model get
  far fewer line items right, mostly because it drops quantities. See [all results](docs/RESULTS.md).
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
  tax base like "DPP" becomes an item with a price. Its records then fail to add up, so it sends more receipts
  to a person than Claude does. Most of those really are wrong, which is the check doing its job.
- **Real OCR text.** Haiku and the tuned model both lose a large part of their line-item accuracy on it. A
  quantity the OCR misses is a quantity no model can read.
- **Long names that run over two lines.** Every system sometimes joins the second line to the wrong item, or
  keeps a product code that the labellers left out.
- **Receipts that do not add up.** Some labels fail the import check themselves, so a correct reading of a
  wrong receipt still goes to a person. That is the safe way round.

## What I learned building it

The tuned model never broke the schema, even without enforcement. Getting the format right was the easy
part. Reading the receipt right was the hard part, and there the small model was only as good as the cheaper
Claude model.

The first speed test gave nonsense: every answer ran to the length limit. The model's own config names a
different end token from the chat format it was trained on, so it never stopped. One line fixed it. Only the
timing showed it.

CORD also has copies of some of its test receipts in its training split. Training on them would have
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

To repeat the whole experiment: `evals.fetch`, `evals.build`, `evals.train`, `evals.predict`, `evals.claude`,
`evals.photos` and `evals.latency`, each with `python -m`. The header of each file shows its options.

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

Project brief from baswe.ai. Built with AI coding tools. MIT licence.
