# Receipt Extraction LoRA: design

- **Author:** Karthikeyan (karthik1210100)
- **Status:** Built, not yet reviewed
- **Date:** 2026-12-14

## The problem

A freight broker gets 40,000 carrier invoices a month in hundreds of layouts. A large model reads them
well, but costs money on every page, and one answer that breaks the schema stops the accounting import.
The question is narrow: **can a small tuned model hold the schema, match a prompted large model on the
fields, and cost less?** "No, ship the prompt" is an allowed answer.

## Goals and ship gates

These pass marks were written before any model was run on the held-out receipts. All of them use the same
200 held-out receipts.

| Gate | Pass mark |
|---|---|
| **1. Schema** | The adapter's free-running output is valid for at least 99% of receipts, and 100% with the schema enforced while decoding |
| **2. Fields** | The adapter's summary-field accuracy and its line-item F1 are each no more than 2 points below the better of Haiku and Sonnet |
| **3. Cost** | At 40,000 documents a month the adapter costs less per 1,000 than the cheapest prompted model, with one rented GPU switched on all month, because invoices arrive all day |
| **4. Speed** | The adapter's p95 time for one document is no longer than the p95 of the fastest prompted model |
| **5. Safe import** | Of the records the import check accepts, at most 2% have a wrong total |

The measured values are in the [README](../README.md#results). Nothing in this table changed after the
held-out run.

**The rule for the recommendation:** ship the adapter only if gates 1 to 4 all pass. If not, ship the
cheapest prompted model that is valid at least 99% of the time and within 2 points of the best one.

Gate 3 can nearly be worked out on paper. A small GPU for a month costs far more than 40,000 short requests
to a cheap model. It stays as it is, because the broker's volume sets it and not the result. The cost of
renting the GPU only for a nightly batch is reported next to it.

**Not goals:** reading the photo (the input is text), freight invoices (see below), several currencies,
training on more than one GPU.

## How it works

```mermaid
flowchart LR
  C[CORD v2: words, boxes, labels] --> L[Lines of text, rebuilt from positions]
  C --> N[Clean record, rebuilt by rules]
  L & N --> S{Split}
  S -- 662 --> T[Train the LoRA adapter]
  S -- 80 --> D[Development: every choice]
  S -- 200 --> H[Held out: one run]
  T --> M[Small model + adapter]
  P[Rules + 4 examples] --> K[Claude Haiku, Claude Sonnet]
  P --> B[Small model, no adapter]
  M & K & B --> H --> R[Saved answers] --> G[Scores, gates, README, demo]
  M -- in service --> I[Import check] -- adds up --> A[Accounting]
  I -- does not --> X[Person]
```

### Data (`evals/fetch.py`, `evals/build.py`, `slotfill/normalise.py`)

1,000 real receipts from CORD v2. [LABELS.md](LABELS.md) has the whole labelling process, the noise that is
left in, and why receipts stand in for freight invoices.

The text is rebuilt from word boxes by position alone. CORD stores words grouped by label, so using its
order would hand every model the answer.

**Copies.** 45 of the 200 held-out receipts have a near-copy in the 800 training receipts. The 58 pool
receipts on the other side were taken out before training. The plan was to report results "with and without"
the copies. Removing them from training is better, because all 200 held-out receipts stay usable. One extra
adapter was trained with the copies left in, to show what they would have done.

### The record (`slotfill/schema.py`)

```
items: [{ name, quantity, unit_price, discount, line_price }]
subtotal, discount, service, tax, total
```

Every key is required, every value may be null, no other key is allowed, amounts are whole rupiah. `parse` is
the only way in: it returns a record or nothing.

### The small model (`slotfill/model.py`, `evals/train.py`)

Qwen3.5 0.8B with a LoRA adapter, trained with a short script. The prompt is one sentence, because the
rules are learned. Loss is taken on the answer only.

Fitting it on a 6 GB card took three fixes, each found by running out of memory:

- The vocabulary has 248,000 entries. Scores for every position of a batch took 2 GB, so they are made for the
  answer positions only, 256 at a time.
- A batch of eight long receipts is over 9,000 tokens. Batches are split into pieces of at most 2,048 tokens,
  and the pieces add up to the same gradient.
- Plain PyTorch runs the model's linear-attention layers slowly and with more memory. `flash-linear-attention`
  halves both. It is optional, and it needs a C compiler and Python's headers.

The settings were picked before any development score: rank 16, alpha 32, learning rate 2e-4, batches of 8,
200 steps. The step count came from the training loss of a first run, which flattened after about 100 steps.
One alternative was tried on the development receipts, a learning rate of 5e-4. It was better on summary
fields and worse on line items, both by less than 80 receipts can tell apart, so the first settings stayed.
Every adapter, from 100 receipts to all 662, gets the same 200 steps.

One bug made the first speed test useless: the model's config names `<|endoftext|>` as the end of an answer, but the chat
format ends with `<|im_end|>`. Every answer ran on to the length limit. The server now names the right token.

### The prompted models (`slotfill/prompt.py`, `evals/claude.py`)

Claude Haiku 5.5 and Claude Sonnet 5.5 get all the rules, the schema, and four worked examples from the
training receipts. The schema is also enforced by the Claude CLI. The same prompt goes to the small model
without its adapter.

The prompt was tuned on the 80 development receipts, like the adapter's settings. Reading Haiku's mistakes on
the first draft led to one rewrite, which gained about 12 points on line items. Most of what was left were
receipts where the label is odd or wrong, so tuning stopped there. Both drafts are scored in
[all results](RESULTS.md#the-development-receipts).

### Validity two ways

Each small-model system runs twice: free, and with `xgrammar` allowing only tokens that keep the output inside
the schema. Enforcing makes validity nearly free, so the real question is whether the values are right.

### Serving (`slotfill/serve.py`)

A small HTTP server from the standard library: receipt text in, record out, one at a time. Before it answers it
adds up the lines and the totals. A record that does not add up is marked for a person.

**vLLM was tried first.** vLLM 0.35 loads the base model and the adapter on the 6 GB card, using about 4.2 GB of
it. Its answers were the same as the ones from transformers on the 3 receipts compared. In a pilot on 30
development receipts sent one at a time, with CUDA graphs off, it averaged 4.7 seconds a receipt. Plain
transformers averaged 3.2 on the first 8 of the same receipts. Sent 8 at a time, vLLM did the 30 in 37 seconds.

With CUDA graphs on, the same 30 averaged 1.8 seconds a receipt, and 8 at a time took 15 seconds, with the
same 30 answers as one at a time. That makes vLLM the server to time and to ship: `slotfill/serve.py --vllm`
keeps the import check in front of it. The held-out answers were made with transformers before vLLM was tried,
so `evals/latency.py` counts how many of vLLM's records match them.

## Evaluation

- **Summary fields:** the five amounts, over all receipts. An empty field counts as right only if the answer
  is null too. An answer outside the schema gets nothing right.
- **Line items (F1):** an item is right only if all five values match. Names ignore case, spacing and word order.
- **Whole receipt:** everything right.
- **Intervals:** 2,000 bootstrap samples of whole receipts. Comparisons resample the same receipts for both
  systems.
- **Import check:** how often the sums catch a wrong record, and how often a wrong total slips through.

**The photos, as a second check.** CORD's text was corrected by people, so every score above is for clean text.
`evals/photos.py` reads the same 200 held-out photos with a real OCR program (RapidOCR), and the tuned model
and Haiku run again on that text. No gate depends on it. It shows how much each one loses.

Word order in names is ignored because CORD scrambles it in some labels. That was decided on development
receipts, before the held-out run.

## Cost (`evals/cost.py`)

- **Claude:** the tokens each held-out request used, at the published price per million. The rules and examples
  are the same in every request, so a running service reads them from the prompt cache at a tenth of the price.
  The one-time cache write is left out. The CLI's own context is in the counts, so they run a little high.
- **The GPU, always on:** an RTX A5000 on RunPod at $0.27 an hour, 730 hours a month, paid whether it works or
  not. Invoices arrive all day, so this is the case that gate 3 uses. Per 1,000 documents it is the monthly bill
  divided by the volume, so the GPU wins only above a break-even volume.
- **The GPU, rented for a nightly batch:** the same price, paid only for the seconds the batch takes, using the
  throughput measured in batches of 8 on the laptop GPU. The rented card is faster than the laptop one, so this
  figure is if anything too high. It leaves out start-up time and the risk of finding no free card.

## What changed from the plan, and why

- **Copies are removed, not only reported.** See "Data" above.
- **The schema got one more field.** Some receipts give a discount on a single item. Without a place for it their
  lines cannot add up, and the import check would send good records to a person.
- **The text is cleaner than a real scan.** CORD keeps only the labelled lines and corrects the words. That is why
  the photos are read again with a real OCR program.

## Alternatives turned down

- **Train on the photos.** A vision model would skip the OCR step, but it is a second project, and it would hide
  whether a mistake came from seeing or from understanding.
- **Let a large model write the training labels.** It is cheaper than people, but then the small model can only
  copy the model it is compared with. CORD's labels were made by people.
- **Repair broken JSON.** A repair step hides how often the schema breaks. Only a code fence around the answer is
  forgiven.
- **Score with another model.** The labels are exact values, so code can compare them.
- **A bigger small model.** A 2B or 4B model needs 4-bit training to fit on 6 GB. The 0.8B model already shows
  where the money goes, and size would not change the price of an idle GPU.

## Known gaps

- **Receipts are not freight invoices.** They are short, in one currency, and mostly from restaurants. Real invoices
  have more pages, more fields and more layouts. The 2-point margins here say nothing about those.
- **All the models may have seen CORD.** It is public. The held-out receipts were kept from the adapter's training,
  but nobody outside can check what is in Qwen's or Claude's own training data.
- **200 receipts are a small test.** They can tell a 10-point gap from none. They cannot settle a 1-point gap.
- **Some labels are wrong.** The tuned model can learn the labellers' habits, and the prompt can only be told about
  the ones someone noticed.
- **One training run per size.** The curve shows the trend. A second random seed could move any point.
- **Clean text only.** The adapter never saw OCR mistakes. On text from a real OCR program it loses as much as
  Haiku does, and both lose most of their line items. Training on OCR text is the obvious next step.
- **Same shops in training.** Near-copies were removed, but other receipts from the same shops were not. The
  tuned model does better on those shops than on new ones, and the gates count both.
- **Speed is from two different places.** The small model ran on a laptop GPU next to the caller. Claude's time
  includes the network and the command-line tool's own work for each request.
- **The cost leaves out people.** Labelling 662 receipts, retraining, and being on call for a GPU are not in the
  table. They all count against the tuned model.

## What reviews changed

Nothing yet. This section is for the review round.
