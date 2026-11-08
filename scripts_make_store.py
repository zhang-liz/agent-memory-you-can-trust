"""Step 1: make the store data and check Alice's seed.

    uv run python scripts_make_store.py

Writes data/store.json (the catalog and customers 1-4). Other customers are generated
on the fly by steps/store_data.customer(id), the same every time.
"""
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent / "steps"))
from store_data import BLOCKED_NAMES, HAND_MADE, catalog, customer  # noqa: E402

out = pathlib.Path(__file__).parent / "data" / "store.json"
data = {"catalog": list(catalog()), "customers": [customer(i) for i in HAND_MADE]}

# Alice's seed: three beats depend on it (build plan v10, section 2)
a = data["customers"][0]
items = {i["name"]: i for o in a["orders"] for i in o["items"]}
jacket = items["Denim Jacket"]
assert jacket["size"] == "S" and jacket["gift_for"] is None, "jacket in S, not yet marked as a gift"
assert next(o for o in a["orders"] if jacket in o["items"])["days_ago"] < 30, "jacket inside the 30-day window"
denim = next(p for p in data["catalog"] if p["name"] == "Denim Jacket")
assert denim["stock"]["M"] > 0, "M in stock for the swap"
gifts = [(i["name"], i["gift_for"]) for i in items.values() if i["returned_days_ago"] and i["gift_for"]]
assert sorted(gifts) == [("Canvas Overshirt", "Noah"), ("Wool Scarf", "Chloe")], gifts
assert not any(s["person"] == "Alice" for s in a["sizes"]), "no size for Alice: 'I wear a medium' must be an add"
assert not any(s["person"] == "Chloe" for s in a["sizes"]), "Chloe's size comes only from the chats"

# generated customers: same every time, no blocked names
sample = [customer(i) for i in range(5, 2005)]
names = {c["name"].lower() for c in sample} | {f["name"].lower() for c in sample for f in c["family"]}
assert not names & BLOCKED_NAMES, names & BLOCKED_NAMES
assert customer(77) == customer(77)

out.write_text(json.dumps(data, indent=1, sort_keys=True))
h = hashlib.sha256(out.read_bytes() + json.dumps(sample, sort_keys=True).encode()).hexdigest()[:16]
print(f"wrote {out.name}: {len(data['catalog'])} products, customers 1-4; data hash {h}")
