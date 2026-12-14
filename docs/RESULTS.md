# All results

Every number on this page is computed from the saved answers in `evals/results` by `python -m evals.report`.
CI fails if they differ. The [README](../README.md) has the main table and the ship gates.

<!-- results -->
## With 95% intervals

| System | Summary fields | Line items (F1) | Whole receipt |
| --- | ---: | ---: | ---: |
| Claude Sonnet 5.5, prompted | 98.7% (97.8% to 99.5%) | 91.9% (88.6% to 94.8%) | 83.5% (78.0% to 88.5%) |
| Claude Haiku 5.5, prompted | 99.0% (98.3% to 99.6%) | 84.9% (80.0% to 89.3%) | 76.0% (70.5% to 81.5%) |
| Qwen3.5 0.8B, tuned, schema enforced | 98.5% (97.7% to 99.2%) | 84.2% (78.6% to 89.3%) | 77.5% (71.5% to 83.5%) |

## Field by field

| Where the receipt or the answer has a value | Sonnet | Haiku | Tuned |
| --- | ---: | ---: | ---: |
| Subtotal | 130 of 134 | 132 of 133 | 131 of 133 |
| Discount | 11 of 14 | 11 of 14 | 9 of 13 |
| Service | 25 of 26 | 25 of 26 | 25 of 25 |
| Tax | 88 of 89 | 88 of 89 | 88 of 88 |
| Total | 192 of 196 | 190 of 194 | 187 of 196 |
| All five (added after the review) | 97.2% | 97.8% | 96.7% |

## How many labels does it take?

The same settings and the same 200 training steps each time, so a smaller set is seen more often.
All with the schema enforced.

| Training receipts | Summary fields | Line items (F1) | Whole receipt |
| --- | ---: | ---: | ---: |
| 100 | 97.8% | 76.6% | 62.0% |
| 200 | 96.8% | 78.3% | 61.5% |
| 400 | 97.9% | 81.0% | 70.0% |
| 662 | 98.5% | 84.2% | 77.5% |

## What copied receipts would have done

45 of the 200 held-out receipts also sit in CORD's training split, word for word or nearly. They were
taken out of training. A second adapter was trained with them left in.

| Line items (F1) | On the 45 with a copy | On the other 155 | On all 200 |
| --- | ---: | ---: | ---: |
| Copies removed (the model in this repository) | 92.0% | 82.4% | 84.2% |
| Copies left in the training set | 93.5% | 86.1% | 87.5% |
| Claude Haiku, prompted | 83.8% | 85.2% | 84.9% |

Two cautions. The second adapter also had 58 more receipts to learn from, so some of its gain is more data,
not memory. And the tuned model does better on the receipts that had a copy even with the copies removed,
while Haiku does not. Receipts from the same shops, too different to count as copies, are still in training,
so the other 155 are not a test of new shops either. The next section splits them further.

## Receipts unlike the training ones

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

## Text from a real OCR program

CORD's text was corrected by people. Here the same 200 photos were read by RapidOCR, with its default settings
and nothing corrected.

| Clean text → OCR text | Summary fields | Line items (F1) | Whole receipt |
| --- | ---: | ---: | ---: |
| Claude Haiku 5.5, prompted | 99.0% → 96.0% | 84.9% → 52.6% | 76.0% → 34.0% |
| Qwen3.5 0.8B, tuned, schema enforced | 98.5% → 95.1% | 84.2% → 50.2% | 77.5% → 36.5% |

Most of the loss is in quantities. RapidOCR often misses a lone "1" in front of an item, so "1 x 17,000" arrives
as "x 17,000". Names come next, from letters and spaces it misreads. A better OCR setup would lose less. This
shows how much clean text flatters every system here, not how good OCR can be.

## The import check

Code adds up the lines and the totals. What does not fit goes to a person.

|  | Accepted | Wrong total among them | Of those, no total in the label | Anything wrong among them | Sent to a person | Of those, really wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Sonnet 5.5, prompted | 187 | 3 | 3 | 26 | 13 | 7 |
| Claude Haiku 5.5, prompted | 182 | 1 | 1 | 37 | 18 | 11 |
| Qwen3.5 0.8B, tuned, schema enforced | 172 | 2 | 2 | 23 | 28 | 22 |

The column "Of those, no total in the label" was added after the review. A receipt whose label has no total counts
as a wrong total for any system that reads one.

## What it took

| | |
|---|---:|
| Training time on the laptop GPU | 9 minutes |
| GPU memory at the peak of training | 2.4 GB |
| Trained weights | 10,822,656 |
| Receipts one GPU can read in a month, in batches of 8 | 9,221,053 |
| Every saved Claude call, development and held out | $2.22 |

## The development receipts

Every choice was made on these 80 receipts: the prompt's wording, the adapter's learning rate, and how names
are compared. The small models here have the schema enforced.

| System | Receipts | Valid | Summary fields | Line items (F1) | Whole receipt |
| --- | ---: | ---: | ---: | ---: | ---: |
| Claude Haiku 5.5, first prompt | 80 | 100.0% | 94.8% | 81.6% | 63.7% |
| Claude Haiku 5.5, final prompt | 80 | 100.0% | 97.8% | 93.7% | 77.5% |
| Claude Sonnet 5.5, final prompt | 80 | 100.0% | 99.2% | 93.8% | 82.5% |
| Qwen3.5 0.8B tuned, learning rate 2e-4 (kept) | 80 | 100.0% | 95.8% | 83.8% | 65.0% |
| Qwen3.5 0.8B tuned, learning rate 5e-4 | 80 | 100.0% | 97.2% | 81.2% | 63.7% |
<!-- /results -->
