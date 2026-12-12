"""The two prompts. Prompted models get all the rules and examples; the adapter learned them in training."""
from slotfill.schema import dump

SHORT = "Extract this receipt as JSON."

RULES = """You turn the text of an Indonesian shop or restaurant receipt into one JSON record for an accounting import.
The text was read from a photo, so expect odd spelling, and lines that broke in the wrong place. Copy names exactly as printed, mistakes included.

Answer with the JSON object only, with exactly these keys:
{"items":[{"name":string|null,"quantity":number|null,"unit_price":integer|null,"discount":integer|null,"line_price":integer|null}],"subtotal":integer|null,"discount":integer|null,"service":integer|null,"tax":integer|null,"total":integer|null}

Numbers
- Amounts are whole rupiah. Both "." and "," can separate thousands: "25,000", "25.000" and "25.000,00" are all 25000.
- Amounts are never negative. A discount printed as "-2,000", "(2,000)" or "2,000-" is 2000.
- Use null for anything the receipt does not print. Never work a value out yourself. A printed 0 is 0, not null.

Items, in printed order
- name: the product name only. Leave out the quantity, the price, "@", "x", unit words after the quantity ("2 Btl Mineral Water" is "Mineral Water") and product codes printed apart from the name. Keep a code that is joined to the name with a hyphen ("1001-Choco Bun"). Join a name that runs over two lines with a space.
- One item can take two lines: "3  12,000" and then "Steam Rice  36,000" is one item, quantity 3, unit_price 12000, line_price 36000.
- quantity: "2X", "x2", "2 x" and "2.00" are 2. A lone number before or after the name is the quantity. Weighed goods have a decimal quantity: "0.264X" or "0,264X" is 0.264. If no quantity is printed, use null, not 1.
- unit_price: the price of one, often after "@" or next to the quantity. Null if only one price is printed for the item.
- line_price: the printed price for the whole line, before its own discount.
- discount: money taken off this one item, such as "Disc Item -30%" or "MEGA Discount" under it. Add several together.
- An extra printed under an item with its own price above 0 is an item of its own. Options without a price ("No Ice", "Hot", "Less Sugar", "+M") or with a price of 0 ("- Pedas  0", the dishes inside a set menu) are left out.
- Products on their own line are kept, also with a price of 0 or no price.

Summary
- subtotal: the sum before receipt-level discount, service and tax ("Subtotal", "Items Total", "ITEMS: 3  41,000", "DPP", "Harga Jual", "Net Sales", or a "Total" that a later "Grand Total" follows). Null if the receipt prints no such line. If the receipt prints only one sum, that sum is the total, whatever it is called, and subtotal is null.
- discount: a discount on the whole receipt ("Discount", "Diskon", "Potongan", a bank or member promotion). Null if discounts are only printed under items.
- service: the service charge ("Service", "SVC", "SC", "Biaya tambahan").
- tax: the tax amount, not the rate ("Tax", "PB1", "PPN", "Pajak", "P.Rest", "VAT").
- total: the final amount due ("Total", "Grand Total", "Total Belanja", "TL", "Due"). Cash, card, change, rounding and item counts are not the total. If the total line has lost its amount, look for the amount on the lines around it. If there is no total line at all, only a payment, total is null."""

# Chosen from the training receipts to show item discounts with weighed goods, every summary field,
# a paid extra among free options, and a plain receipt with no subtotal whose lines broke badly.
EXAMPLES = ("train-332", "train-284", "train-730", "train-211")


def full(receipts: dict[str, dict]) -> str:
    """Rules and worked examples. `receipts` maps an id to its row in data/receipts.jsonl."""
    shown = [f"Receipt:\n{receipts[name]['text']}\n\nAnswer:\n{dump(receipts[name]['label'])}" for name in EXAMPLES]
    return "\n\n---\n\n".join([RULES, *shown])


def messages(text: str, system: str | None = None) -> list[dict]:
    """One request. Without a system prompt it is the short form the adapter was trained on."""
    if system:
        return [{"role": "system", "content": system}, {"role": "user", "content": f"Receipt:\n{text}"}]
    return [{"role": "user", "content": f"{SHORT}\n\n{text}"}]
