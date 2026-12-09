"""Connections, graph names, and loading a customer.

One graph per customer: user_c<id>. One shared graph: store_catalog.
Two logins, both passed in code (never one shared env variable):
  admin  - the app's loader and the memory write tools
  reader - read only: GRAPH.RO_QUERY on user_c* and store_catalog, nothing else
"""
import json
import os
import pathlib
import time

import falkordb
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

HOST = os.getenv("FALKORDB_HOST", "localhost")
PORT = int(os.getenv("FALKORDB_PORT", "6379"))
ADMIN = {"username": "default", "password": os.getenv("FALKORDB_ADMIN_PASSWORD", "admin-local-only")}
READER = {"username": "reader", "password": os.getenv("FALKORDB_READER_PASSWORD", "reader-local-only")}
CATALOG = "store_catalog"
DAY_MS = 86_400_000


def graph_name(customer_id: int) -> str:
    """The app turns the login's customer id into one graph name. The model never sees it."""
    return f"user_c{int(customer_id)}"


def admin_db():
    return falkordb.FalkorDB(host=HOST, port=PORT, **ADMIN)


def reader_db():
    return falkordb.FalkorDB(host=HOST, port=PORT, **READER)


def now_ms() -> int:
    return int(time.time() * 1000)


def store_json():
    return json.loads((ROOT / "data" / "store.json").read_text())


# ---------------------------------------------------------------- loading
# Separate statements: an UNWIND over an empty list would drop the rows after it.
LOAD_CUSTOMER = [
    "CREATE (:Person {me:true, name:$name})",
    "UNWIND $people AS pn CREATE (:Person {name:pn})",
    """UNWIND $family AS f
       MATCH (me:Person {me:true}), (p:Person {name:f.name}) WHERE p.me IS NULL
       CREATE (me)-[:FAMILY {role:f.role, current:true, since:$t0, src:'seed'}]->(p)""",
    """UNWIND $sizes AS s
       MATCH (p:Person {name:s.person}) WHERE p.me IS NULL
       MERGE (z:Size {name:s.size})
       CREATE (p)-[:WEARS_SIZE {current:true, since:$t0, src:'seed'}]->(z)""",
    """UNWIND $likes AS l
       MATCH (me:Person {me:true}) MERGE (st:Style {name:l})
       CREATE (me)-[:LIKES {current:true, since:$t0, src:'seed'}]->(st)""",
    """UNWIND $orders AS o
       MATCH (me:Person {me:true})
       CREATE (me)-[:PLACED {src:'sync'}]->(ord:Order {id:o.id, at:o.at})
       WITH ord, o UNWIND o.items AS it
       CREATE (ord)-[:CONTAINS {src:'sync'}]->(:Item {id:it.id, sku:it.sku, name:it.name,
                                                      size:it.size, returned_at:it.returned_at})""",
    """UNWIND $orders AS o UNWIND o.items AS it
       MATCH (i:Item {id:it.id}), (p:Person {name:it.gift_for}) WHERE p.me IS NULL
       CREATE (i)-[:FOR {src:'sync'}]->(p)""",
]


ITEM_NAMES = "CREATE FULLTEXT INDEX FOR (i:Item) ON (i.name)"   # find_items searches item names with it


def customer_params(c: dict, t: int) -> dict:
    """Turn one customer from store_data into query parameters. Days ago become epoch ms."""
    people = sorted({f["name"] for f in c["family"]} | {s["person"] for s in c["sizes"]}
                    | {i["gift_for"] for o in c["orders"] for i in o["items"] if i["gift_for"]})
    orders = [{"id": o["id"], "at": t - o["days_ago"] * DAY_MS,
               "items": [{**{k: i[k] for k in ("id", "sku", "name", "size", "gift_for")},
                          "returned_at": None if i["returned_days_ago"] is None
                          else t - i["returned_days_ago"] * DAY_MS} for i in o["items"]]}
              for o in c["orders"]]
    return {"name": c["name"], "people": people, "family": c["family"], "sizes": c["sizes"],
            "likes": c["likes"], "orders": orders, "t0": t - 120 * DAY_MS}


def load_customer(db, c: dict, t: int | None = None):
    """Orders are a read-only sync from the store's order system (src 'sync').
    Family, sizes and likes from before the demo are src 'seed'. The agent writes src 'chat'."""
    g = db.select_graph(graph_name(c["id"]))
    params = customer_params(c, t or now_ms())
    for q in LOAD_CUSTOMER:
        g.query(q, params)
    g.query(ITEM_NAMES)


def load_catalog(db, products):
    g = db.select_graph(CATALOG)
    if CATALOG in db.list_graphs():
        g.delete()
    g.query("""UNWIND $ps AS p
               CREATE (pr:Product {sku:p.sku, name:p.name, category:p.category})
               WITH pr, p UNWIND keys(p.stock) AS s
               MERGE (z:Size {name:s})
               CREATE (pr)-[:IN_STOCK {qty:p.stock[s]}]->(z)""", {"ps": products})


def reset_customer(customer_id: int, db=None):
    """Clear one customer's graph and reload the seed orders. Run only at the start of a
    sequence: the chat (Chat and Message nodes) lives in the same graph and goes too."""
    from store_data import customer
    db = db or admin_db()
    name = graph_name(customer_id)
    if name in db.list_graphs():
        db.select_graph(name).delete()
    load_customer(db, customer(customer_id))
