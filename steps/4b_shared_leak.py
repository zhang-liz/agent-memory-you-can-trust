"""Step 12: the leak slide, from a real run. No model.

Most apps keep every customer in one shared store, so every query needs a customer filter.
This puts Alice, Alex and Tom in one small shared graph and runs the same question twice:
with the filter, and with it forgotten.

    uv run python steps/4b_shared_leak.py
"""
from store import admin_db, customer_params, now_ms
from store_data import customer

SHARED = "scratch_shared_store"
db = admin_db()
if SHARED in db.list_graphs():
    db.select_graph(SHARED).delete()
g = db.select_graph(SHARED)
for cid in (1, 3, 4):  # Alice, Alex, Tom
    p = customer_params(customer(cid), now_ms())
    g.query("""CREATE (c:Person {id:$cid, name:$name})
               WITH c UNWIND $orders AS o
               CREATE (c)-[:PLACED]->(ord:Order {id:o.id})
               WITH ord, o UNWIND o.items AS it
               CREATE (ord)-[:CONTAINS]->(i:Item {name:it.name, gift_for:it.gift_for})""",
            {"cid": cid, **p})
    g.query("""MATCH (c:Person {id:$cid})-[:PLACED]->()-[:CONTAINS]->(i:Item) WHERE i.gift_for IS NOT NULL
               MERGE (p:Person {name:i.gift_for, of:$cid}) CREATE (i)-[:FOR]->(p)""", {"cid": cid})

# the two queries on slide 17, word for word
WITH_FILTER = """MATCH (c:Person)-[:PLACED]->()
  -[:CONTAINS]->()-[:FOR]->(p)
WHERE c.id = $uid
RETURN p.name"""
WITHOUT = """MATCH (c:Person)-[:PLACED]->()
  -[:CONTAINS]->()-[:FOR]->(p)

RETURN p.name"""
try:
    ok = sorted(r[0] for r in g.ro_query(WITH_FILTER, {"uid": 1}).result_set)
    leak = sorted(r[0] for r in g.ro_query(WITHOUT, {"uid": 1}).result_set)
    print("Gift people, WITH the filter:   ", ok)
    print("Gift people, WHERE forgotten:   ", leak)
    assert ok == ["Chloe", "Noah"]
    assert leak == ["Chloe", "Karen", "Noah", "Ryan"], "Alex's gift for Ryan and Tom's for Karen come back"
finally:
    g.delete()
