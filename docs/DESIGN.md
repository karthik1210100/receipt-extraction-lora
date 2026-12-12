# Receipt Extraction LoRA: design

- **Author:** Karthikeyan (karthik1210100)
- **Status:** Building
- **Date:** 2026-12-12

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

Qwen3.5 0.8B with a LoRA adapter, trained with a 130-line script. The prompt is one sentence, because the
rules are learned. Loss is taken on the answer only. The model's 248,000-word vocabulary made the first
attempt run out of memory, so scores are computed for the answer positions only, 256 at a time.

### The prompted models (`slotfill/prompt.py`, `evals/claude.py`)

Claude Haiku 5.5 and Claude Sonnet 5.5 get all the rules, the schema, and four worked examples from the
training receipts. The schema is also enforced by the Claude CLI. The same prompt goes to the small model
without its adapter.

The prompt was tuned on the 80 development receipts like the adapter's settings were. The first draft got
81% of line items right with Haiku. Reading its mistakes led to one rewrite, which got 94%. Most of what was left
were receipts where the label is odd or wrong, so tuning stopped there.

### Validity two ways

Each small-model system runs twice: free, and with `xgrammar` allowing only tokens that keep the output inside
the schema. Enforcing makes validity nearly free, so the real question is whether the values are right.

### Serving (`slotfill/serve.py`)

A small HTTP server from the standard library: receipt text in, record out, one at a time. Before it answers it
adds up the lines and the totals. A record that does not add up is marked for a person.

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
