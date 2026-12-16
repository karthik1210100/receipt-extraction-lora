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

The tuned model kept to the schema on every receipt, with or without help, but it read more totals wrong than
either Claude model. Over all 200 receipts its line items came close to Haiku's, and Sonnet beat both clearly.
Much of that comes from shops it had seen: on receipts unlike any it trained on, it fell well behind Haiku. At
40,000 receipts a month one always-on GPU costs about as much as Sonnet and far more than Haiku. So the rule
written before the test says: ship the prompt, and use Sonnet.

Served by vLLM on a laptop GPU, the small model had a lower p95 time than either Claude model. That comparison is
not like for like: Claude's times include thinking and the network, and on the receipts where Sonnet did not
think, it was about as quick. Rented only for a nightly batch, the same GPU would cost a fraction of Haiku. That
would pass the cost gate, but the tuned model would still fail the fields gate, and the batch figure leaves out
start-up time. So even for a nightly batch, the rule says ship the prompt.

<!-- results -->
**200 held-out receipts, each system run once.**

| System | Valid | Summary fields | Summary, filled cells | Line items (F1) | Whole receipt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5, prompted | 100.0% | 98.7% | 97.2% | 91.9% | 83.5% |
| Claude Haiku 5.5, prompted | 100.0% | 99.0% | 97.8% | 84.9% | 76.0% |
| Qwen3.5 0.8B, same prompt | 88.5% | 68.4% | 51.6% | 12.6% | 1.0% |
| The same, schema enforced | 96.5% | 74.9% | 58.0% | 13.3% | 1.0% |
| Qwen3.5 0.8B, tuned | 100.0% | 98.5% | 96.7% | 84.2% | 77.5% |
| The same, schema enforced | 100.0% | 98.5% | 96.7% | 84.2% | 77.5% |

A line item is right only when its name, quantity, unit price, discount and line price all match the label.
"Whole receipt" needs every item and every amount. Enforcing the schema cannot save an answer that never ends:
the untuned model repeated an item until the length limit on 7 receipts. Totals read wrong, of 200: Sonnet 4, Haiku 4, the tuned model 9.

"Summary, filled cells" was added after the review. It leaves out the cells that are empty in both the label and
the answer, 54.1% to 54.5% of them for Claude and the tuned model, which "Summary fields" counts as right. On filled
cells the tuned model is -1.1 points against Haiku, where "Summary fields" has it -0.5 points.

How far the tuned model, schema enforced, is ahead of each Claude model, with a 95% interval:

| Against | Summary fields | Line items (F1) | Whole receipt |
| --- | ---: | ---: | ---: |
| Claude Sonnet 5.5 | -0.2 points (-1.2 to +0.8) | -7.7 points (-13.4 to -2.4) | -6.0 points (-12.0 to +0.0) |
| Claude Haiku 5.5 | -0.5 points (-1.3 to +0.3) | -0.8 points (-5.9 to +3.9) | +1.5 points (-4.5 to +7.5) |

**Receipts unlike the training ones.**

Added after the review. The gates count all 200 receipts, but the tuned model trained on other receipts from
many of the same shops. Here the 155 held-out receipts with no near-copy in training are split two ways: by how
close the closest training receipt is, as the share of four-letter runs they have in common (a near-copy is 0.7
or more), and by how many of the receipt's item names some training label also has. The cut at 0.3 was chosen
after the review, not before the run.

| Line items (F1) | Receipts | Tuned | Haiku | Sonnet | Tuned against Haiku, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| No near-copy in training | 155 | 82.4% | 85.2% | 92.1% | -2.8 points (-8.7 to +2.5) |
| Closest training receipt under 0.3 | 73 | 77.5% | 87.1% | 93.1% | -9.6 points (-18.0 to -1.6) |
| Closest training receipt 0.3 to 0.7 | 82 | 89.7% | 82.5% | 90.6% | +7.3 points (+1.7 to +13.3) |
| Under half the item names on a training label | 93 | 76.3% | 83.7% | 93.5% | -7.5 points (-15.9 to +0.1) |
| At least half the item names on a training label | 62 | 94.5% | 88.1% | 89.5% | +6.4 points (+0.6 to +13.4) |

**The ship gates, set before the run.**

| Gate | Pass mark | Measured | Result |
| --- | --- | --- | --- |
| Schema | 99% valid when free, 100% when enforced | 100.0% free, 100.0% enforced | pass |
| Fields | At most 2 points behind the best prompted Claude | summary -0.5 points, line items -7.7 points | **fail** |
| Cost | Cheaper than the cheapest prompted Claude at 40,000 a month | $4.93 against $0.45 per 1,000 | **fail** |
| Speed | p95 no longer than the fastest prompted Claude | 3.4 s against 5.8 s, not like for like | pass |
| Safe import | At most 2% of accepted records have a wrong total | 2 of 172 (1.2%), 2 where the label has no total | pass |

**Ship the prompt, with Claude Sonnet 5.5.** The rule was fixed in advance: the adapter ships only if the first four gates all pass.

Added after the review. The verdict stays as the rule gave it.

- **Gate 4 is not like for like.** The tuned model's times come from vLLM 0.35 with CUDA graphs, timed apart from the
  transformers run whose answers are scored (193 of 200 records the same). Claude's times include its thinking and
  the network. On the 136 receipts where Sonnet did not think, its p95 is 3.3 s against the tuned model's 3.4 s.
  Haiku thought on all but 10, too few for a p95.
- **Gate 5 counted label errors.** Every wrong total among the accepted records, for all three systems, is on a
  receipt whose label has no total. No accepted record contradicts a labelled total. test-037, for one, has no total in its label, and all three read 20,000 from it.

**Cost and time for one receipt.**

|  | Per 1,000 | 40,000 a month | p50 | p95 |
| --- | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5, prompted | $5.15 | $206.19 | 2.4 s | 5.8 s |
| Claude Haiku 5.5, prompted | $0.45 | $17.88 | 2.8 s | 7.1 s |
| Tuned model, own GPU always on | $4.93 | $197.10 | 1.3 s | 3.4 s |
| Tuned model, GPU rented only for a nightly batch | $0.02 | $0.85 | next morning | next morning |

The always-on GPU becomes cheaper than Sonnet above 38,237 receipts a month, and cheaper than Haiku above 440,841.

**What Claude's numbers include.**

Added after the review. `evals/claude.py` asked the CLI to switch thinking off (`MAX_THINKING_TOKENS=0`). It did
not. Every request also took 2 turns of the CLI.

|  | Thought on | Thinking, share of output tokens | Per 1,000, as gate 3 counts it | Without thinking tokens | The CLI's own bill |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5, prompted | 64 of 200 | 20.1% | $5.15 | $4.47 | $6.64 |
| Claude Haiku 5.5, prompted | 190 of 200 | 59.1% | $0.45 | $0.25 | $0.52 |

Gate 3 prices the tokens in the CLI's usage counts: the fixed prompt as a cache read, the rest as plain input, the
output with its thinking. It leaves out the extra price of writing each receipt into the cache, and whatever else
the CLI's bill holds. Only the bill's total was saved, so that gap cannot be split further. The highest of these for Claude Haiku 5.5 is still below the GPU's $4.93, so gate 3 fails on any of them.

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
- The tuned model has seen other receipts from many of the same shops. On held-out receipts far from every
  training receipt it is well behind Haiku, and where it has seen most of the item names it is ahead. That
  slice, and its cut, came after the review.
- Thinking was not switched off. The CLI was asked to turn it off and did not, so Claude's cost and time include
  it. No run without thinking was made, so how much Claude's accuracy owes to it is not known.
- Haiku's prompt was tuned on its mistakes on the 80 development receipts. Its line-item score fell much
  more from those to the held-out ones than the tuned model's or Sonnet's did. Tuning a prompt on a small
  set flatters it the same way as tuning a model.
- CORD is public, so Qwen and Claude may have seen these receipts while they were made.
- The small model's time is from vLLM on a laptop GPU next to the caller, timed apart from the run that was
  scored. Claude's time is the API time for each request, with the network and the thinking. Claude's cost is
  worked out from its token counts, and the CLI's own bill was higher. Prices are list prices on 12 December 2026.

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
part. Reading the receipt right was the hard part. There the small model did best on shops it had seen, and
fell behind even the cheaper Claude model on new ones.

The first speed test gave nonsense: every answer ran to the length limit. The model's own config names a
different end token from the chat format it was trained on, so it never stopped. One line fixed it. Only the
timing showed it.

CORD also has copies of some of its test receipts in its training split. Training on them would have
flattered the small model on exactly those receipts, so they were removed from training first. A second
adapter trained with them left in shows the difference.

## Run it

### Check the recorded experiment on a CPU

From the repository root, use Python 3.12 or later. This command scores saved predictions
without downloading weights, starting a server or running inference.

```bash
python -m evals.report
```

A matching report verifies the scoring of the recorded outputs. To check generalization,
compare the results on unseen shops with the overall line-item score. Schema validity alone
does not tell you whether the extracted totals are correct.

### Run the test suite and build the demo

The tests need pytest. Install it in a separate environment so it does not change your
system Python. The install may require network access.

```bash
python -m venv .venv
. .venv/bin/activate            # bash or zsh
python -m pip install pytest
python -m pytest
python -m web.build             # builds the demo into dist/
```

### Serve the tuned model

With an NVIDIA GPU of 6 GB:

```bash
python -m pip install -r requirements.txt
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

## Licence

- **Code:** MIT, see [LICENSE](LICENSE).
- **Data:** `data/receipts.jsonl`, and the saved answers in `evals/results/` that are read from the same receipts,
  are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They come from
  [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) by Clova AI. Changes: the text of each receipt
  was rebuilt from CORD's word boxes, each label was rebuilt as one record by the rules in `slotfill/normalise.py`,
  and every receipt was given a split.
- **Adapter:** `adapter/` is under Apache 2.0, like its base model Qwen3.5 0.8B.

Project brief from baswe.ai. Built with AI coding tools. MIT licence.
