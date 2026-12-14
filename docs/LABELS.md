# How the labels were made

Two steps made the labels. CORD's authors did the first. The code in `slotfill/normalise.py` does the second.

## Step 1: people labelled real receipts

The receipts are [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2): 1,000 photographed
receipts from shops and restaurants in Indonesia, published by Clova AI under CC BY 4.0. Each word has its
box, its text, and a class such as `menu.price` or `sub_total.tax_price`. The authors checked and corrected
the labels once more for version 2. Their repository lists the classes but does not say how many
people labelled each receipt or how often they agreed, so that is unknown here too.

**Why receipts and not freight invoices.** No set of 1,000 real freight invoices with an open licence was
found. Invented invoices would test whether a model can read my generator. Real receipts have what makes
the job hard: hundreds of layouts, bad print, broken lines, and two ways to write a number. The method
carries over to freight. The scores do not.

**What CORD already cleaned.** The text is not raw OCR. Only labelled lines are in the file, so shop names,
addresses, dates and slogans are gone, and the words were corrected by people. Every system here gets the
same clean text, but all of them would do worse on the output of a real scanner.

## Step 2: rules turned the print into values

CORD copies the print: "25,000", "1X", "@11000", "8.500,00", "(4.200)". An accounting import needs values.
The rules were written by looking at the 800 pool receipts only. They are the same for every split, they
never see a model's answer, and they never repair a label.

| Print | Rule | Record |
|---|---|---|
| `25,000` `25.000` `25.000,00` `Rp 25.000` | Both marks separate thousands. One or two digits at the end are a fraction, and are rounded | `25000` |
| `-7,800` `800 -` `(4.200)` | Amounts are positive. The field says whether it is a discount | `7800` `800` `4200` |
| `10% 4,818` `Pb1 10% 7,000` | Drop the rate, keep the amount | `4818` `7000` |
| `10.000%` `-` | No amount there | `null` |
| `1X` `x3` `*4 Pcs` `1.00` | Quantity | `1` `3` `4` `1` |
| `0,292X` `0.264X` `1,000` | In a quantity the mark is always a decimal point | `0.292` `0.264` `1` |
| One item as an object, or many as a list | Always a list | `items` |
| Two discounts on one item | Added up | one `discount` |
| A value printed twice in the summary | The first readable one | one value |
| An extra under an item, with a price above 0 | A line of its own | an item |
| An option with no price or a price of 0 ("No Ice") | Left out | |
| A charge that is neither service nor tax ("Biaya CC") | Added to service | `service` |
| A value the receipt does not print | Never worked out from the others | `null` |

Item codes, cash, change, card payments, rounding lines and item counts are not in the record.

**One change to the planned schema.** The first plan had no discount on an item. Some receipts have one, and
without it their lines cannot add up to the subtotal. So `discount` became the fifth field of
an item. Quantity is a number and not a whole number, because some shops sell by weight.

## Noise that is still in the labels

<!-- results -->
747 of the 800 pool labels (93.4%) pass the import check that the server uses. The others:

| What is wrong with the label | Receipts |
| --- | ---: |
| No total | 21 |
| The lines do not add up to the subtotal | 19 |
| The subtotal, discount, service and tax do not add up to the total | 19 |
| Quantity times unit price is not the line price | 2 |

Most receipts without a total are ones where only the payment was labelled. Of 2,132 items,
8 have no name in the label, and 84 have a name whose words are not in that order in the text.
Some of those names run over two lines. In others CORD put the words in the wrong order, so the scores
ignore word order in names. 31 receipts (3.9%) have a discount on a single item.

A wrong label costs every system the same. It may cost a prompted model slightly more than a tuned one, because
the tuned model can learn a habit of the labellers that no rule states. Held-out labels were not changed,
not even the ones that are clearly wrong.

## Splits

| Split | Receipts | Used for |
|---|---:|---|
| Training | 662 | Training the adapter, and the four examples in the prompt |
| Development | 80 | Every choice: the prompt's wording, the learning rate, how names are compared. Drawn at random from pool receipts that have no near-copy in the pool |
| Removed | 58 | Nothing, except to measure what they would have done |
| Held out | 200 | CORD's own validation and test splits. Run once, at the end |

**The copies.** CORD contains some receipts more than once. 45 of the 200 held-out receipts have a near-copy in
the pool, and for 20 of them the text is the same to the letter. Training on those would test memory.
<!-- /results -->

"Near-copy" means the two texts share at least 70% of their four-letter runs. Pairs sampled from the pool at
that level were the same receipt, or the same order on another day. The pool receipts on the other side of
those pairs were removed before any training.
