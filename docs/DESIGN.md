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
