"""Step 3 and 8: load many customer graphs, then check that deleting one leaves Alice alone.

    uv run python scripts_load_all.py --graphs 100000     # on the show machine; nothing else running
    uv run python scripts_load_all.py --graphs 2000       # a laptop-sized test
    uv run python scripts_load_all.py --check             # count, Alice's swap, delete one, swap again

Customers are generated on the fly from the seed (steps/store_data.py), the same every time.
Memory use is written to results_scale.json for Q&A only: no numbers on stage.
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import random
import sys
import threading

sys.path.insert(0, str(pathlib.Path(__file__).parent / "steps"))
import memory as M  # noqa: E402
from store import (CATALOG, admin_db, graph_name, load_catalog, load_customer,  # noqa: E402
                   now_ms, store_json)
from store_data import customer  # noqa: E402

local = threading.local()


def db():
    if not hasattr(local, "db"):
        local.db = admin_db()
    return local.db


def load_one(cid, t):
    """Skips a graph that exists: a rerun resumes, and Alice's chats (stage.py prep) stay."""
    if not db().connection.exists(graph_name(cid)):
        load_customer(db(), customer(cid), t)


def customer_graphs(d):
    return [n for n in d.list_graphs() if n.startswith("user_c")]


def alice_swap(d):
    return M.do_swap_options(d.select_graph(graph_name(1)), d.select_graph(CATALOG), "denim jacket", now_ms())


ap = argparse.ArgumentParser()
ap.add_argument("--graphs", type=int)
ap.add_argument("--check", action="store_true")
ap.add_argument("--workers", type=int, default=8)
a = ap.parse_args()
d = admin_db()

if a.graphs:
    load_catalog(d, store_json()["catalog"])
    t = now_ms()
    with cf.ThreadPoolExecutor(a.workers) as pool:
        for i, _ in enumerate(pool.map(lambda c: load_one(c, t), range(1, a.graphs + 1), chunksize=200)):
            if (i + 1) % 10_000 == 0:
                print(f"{i + 1:,} loaded", flush=True)
    n = len(customer_graphs(d))
    assert n >= a.graphs, n
    mem = d.connection.info("memory")
    out = pathlib.Path(__file__).parent / "results_scale.json"
    out.write_text(json.dumps({"customer_graphs": n, "used_memory_human": mem["used_memory_human"],
                               "note": "Q&A only. Not shown on stage."}, indent=1))
    print(f"OK: {n:,} customer graphs; memory use saved to {out.name}")

if a.check:
    names = customer_graphs(d)
    alice = d.select_graph(graph_name(1))
    if "no gift" in alice_swap(d):  # Alice has no chats yet: write chats 1 and 2's facts, no model
        tt = iter(range(now_ms(), now_ms() + 10**9, 1000))
        M.save(alice, "family", "Chloe", "sister", "My sister Chloe", ts=next(tt))
        M.save(alice, "size", "Chloe", "S", "Chloe wears a small", ts=next(tt))
        M.save(alice, "gift", "Chloe", "denim jacket", "The denim jacket was a gift for Chloe", ts=next(tt))
        M.save(alice, "size", "Chloe", "M", "Chloe is a medium now", ts=next(tt))
    before = alice_swap(d)
    victim = random.Random(7).choice([n for n in names if n not in {graph_name(i) for i in range(1, 5)}])
    d.select_graph(victim).delete()
    after = alice_swap(d)
    assert after == before, (before, after)
    assert len(customer_graphs(d)) == len(names) - 1
    print(f"OK: {len(names):,} customer graphs; deleted {victim}; Alice's swap answer is the same:\n   {after}")
