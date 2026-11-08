"""Store data: the catalog, four hand-made customers, and any number of generated ones.

Everything is fixed by a seed, so two runs give the same data.
Dates are stored as "days ago"; the loader turns them into epoch ms at load time,
so Alice's return window is open on any day you run the demo.
"""
import functools
import random

from faker import Faker

SEED = 20261209
SIZES = ["XS", "S", "M", "L", "XL"]
STYLES = ["casual", "formal", "outdoor", "sporty"]
BLOCKED_NAMES = {"priya", "acme", "sarah chen", "sarah", "maya"}  # never on stage or in the data

# ---------------------------------------------------------------- catalog
_JACKETS = ["Denim Jacket", "Field Jacket", "Rain Shell", "Quilted Vest", "Wool Overcoat",
            "Bomber Jacket", "Fleece Pullover", "Puffer Jacket", "Chore Coat", "Trail Anorak",
            "Corduroy Jacket", "Linen Blazer", "Canvas Overshirt", "Waxed Jacket", "Track Jacket"]
_TOPS = ["Oxford Shirt", "Flannel Shirt", "Crew Tee", "Henley", "Polo Shirt", "Merino Sweater",
         "Cable Knit", "Hoodie", "Linen Shirt", "Chambray Shirt", "Turtleneck", "Rugby Shirt",
         "Tank Top", "Long Sleeve Tee", "Quarter Zip", "Cardigan", "Silk Blouse", "Wrap Top",
         "Tunic", "Base Layer", "Camp Shirt", "Waffle Tee", "Boat Neck Top", "Peasant Blouse",
         "Running Tee", "Dress Shirt", "Mock Neck", "Shacket", "Sweatshirt", "Thermal Top"]
_ACCESSORIES = ["Wool Scarf", "Knit Beanie", "Leather Gloves", "Canvas Tote", "Bucket Hat"]


@functools.cache
def catalog():
    """About 50 products. Every jacket and top comes in XS to XL; accessories are one size."""
    rnd = random.Random(SEED)
    products = []
    for i, name in enumerate(_JACKETS + _TOPS + _ACCESSORIES):
        cat = "jacket" if name in _JACKETS else "top" if name in _TOPS else "accessory"
        sizes = ["OS"] if cat == "accessory" else SIZES
        stock = {s: rnd.choice([0, 2, 5, 9, 14]) for s in sizes}
        products.append({"sku": f"P{100 + i}", "name": name, "category": cat, "stock": stock})
    by_name = {p["name"]: p for p in products}
    by_name["Denim Jacket"]["stock"]["M"] = 6  # the swap needs M in stock
    return tuple(products)  # cached: read it, never change it


# ---------------------------------------------------------------- hand-made customers
@functools.cache
def _sku(name):
    return next(p["sku"] for p in catalog() if p["name"] == name)


def _item(iid, name, size, returned_days_ago=None, gift_for=None):
    return {"id": iid, "sku": _sku(name), "name": name, "size": size,
            "returned_days_ago": returned_days_ago, "gift_for": gift_for}


def alice():
    """Customer 1. Three beats depend on this seed (build plan, section 2).

    - The Denim Jacket in S, bought 6 days ago (inside the 30-day window), NOT marked as a gift:
      chat 1 has to mark it for Chloe.
    - Two returned gifts marked at checkout: a Wool Scarf for Chloe, a Canvas Overshirt for Noah.
    - Noah is a friend from earlier memory (src 'seed') with a current size. Chloe's size
      comes only from the chats, so the open question reads her ended S and her current M.
    - No size for Alice herself, so "I wear a medium" in chat 1 is an add.
    """
    return {
        "id": 1, "name": "Alice",
        "orders": [
            {"id": "o1001", "days_ago": 6, "items": [_item("i1", "Denim Jacket", "S")]},
            {"id": "o0907", "days_ago": 61, "items": [
                _item("i2", "Wool Scarf", "OS", returned_days_ago=52, gift_for="Chloe"),
                _item("i3", "Canvas Overshirt", "L", returned_days_ago=50, gift_for="Noah")]},
            {"id": "o0811", "days_ago": 88, "items": [_item("i4", "Flannel Shirt", "M")]},
        ],
        # memory from before the demo (src 'seed'); the evals count src 'chat' only
        "family": [{"name": "Noah", "role": "friend"}],
        "sizes": [{"person": "Noah", "size": "L"}],
        "likes": [],
    }


def bob():
    """Customer 2. On stage he asks about his returned gifts: a different graph, a different answer."""
    return {
        "id": 2, "name": "Bob",
        "orders": [
            {"id": "o2001", "days_ago": 9, "items": [_item("i1", "Field Jacket", "L")]},
            {"id": "o1950", "days_ago": 40, "items": [
                _item("i2", "Merino Sweater", "M", returned_days_ago=33, gift_for="Ellen")]},
        ],
        "family": [{"name": "Ellen", "role": "partner"}],
        "sizes": [{"person": "Ellen", "size": "S"}],
        "likes": [],
    }


def alex():
    """Customer 3. Has returned gifts, so the leak slide shows them."""
    return {
        "id": 3, "name": "Alex",
        "orders": [{"id": "o3001", "days_ago": 45, "items": [
            _item("i1", "Hoodie", "XL", returned_days_ago=40, gift_for="Ryan")]}],
        "family": [{"name": "Ryan", "role": "brother"}],
        "sizes": [{"person": "Ryan", "size": "XL"}],
        "likes": [],
    }


def tom():
    """Customer 4. Has returned gifts, so the leak slide shows them."""
    return {
        "id": 4, "name": "Tom",
        "orders": [{"id": "o4001", "days_ago": 20, "items": [
            _item("i1", "Oxford Shirt", "L", returned_days_ago=14, gift_for="Karen")]}],
        "family": [{"name": "Karen", "role": "parent"}],
        "sizes": [{"person": "Karen", "size": "M"}],
        "likes": [],
    }


HAND_MADE = {1: alice, 2: bob, 3: alex, 4: tom}


# ---------------------------------------------------------------- generated customers
_FAKE = Faker("en_US")


def _first_name(fake):
    while True:
        n = fake.first_name()
        if n.lower() not in BLOCKED_NAMES:
            return n


def customer(cid: int):
    """Customer cid. 1-4 are hand-made; any other id is generated from the seed, the same every time."""
    if cid in HAND_MADE:
        return HAND_MADE[cid]()
    rnd = random.Random(SEED * 1_000_003 + cid)
    fake = _FAKE
    fake.seed_instance(SEED + cid)
    products = catalog()
    me = _first_name(fake)
    family = []
    for role in rnd.sample(["sister", "brother", "partner", "parent", "friend"], rnd.randint(0, 2)):
        name = _first_name(fake)
        if name != me and all(f["name"] != name for f in family):
            family.append({"name": name, "role": role})
    orders = []
    for o in range(rnd.randint(1, 3)):
        items = []
        for k in range(rnd.randint(1, 2)):
            p = rnd.choice(products)
            size = rnd.choice(list(p["stock"]))
            gift = rnd.choice(family)["name"] if family and rnd.random() < 0.3 else None
            ret = rnd.randint(1, 20) if rnd.random() < 0.2 else None
            items.append(_item(f"i{o}{k}", p["name"], size, returned_days_ago=ret, gift_for=gift))
        days = rnd.randint(25, 200)
        for it in items:
            if it["returned_days_ago"] is not None:
                it["returned_days_ago"] = min(it["returned_days_ago"], days)
        orders.append({"id": f"o{cid}-{o}", "days_ago": days, "items": items})
    sizes = [{"person": f["name"], "size": rnd.choice(SIZES)} for f in family if rnd.random() < 0.5]
    likes = rnd.sample(STYLES, rnd.randint(0, 2))
    return {"id": cid, "name": me, "orders": orders, "family": family, "sizes": sizes, "likes": likes}
