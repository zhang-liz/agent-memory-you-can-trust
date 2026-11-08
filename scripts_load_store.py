"""Step 2: load the catalog and customers 1-4, then check both logins.

    docker compose up -d
    uv run python scripts_load_store.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent / "steps"))
from store import (CATALOG, admin_db, graph_name, load_catalog, reader_db,  # noqa: E402
                   reset_customer, store_json)

data = store_json()
db = admin_db()
load_catalog(db, data["catalog"])
for c in data["customers"]:
    reset_customer(c["id"], db)

# counts equal the JSON
cat = db.select_graph(CATALOG)
assert cat.ro_query("MATCH (p:Product) RETURN count(p)").result_set[0][0] == len(data["catalog"])
for c in data["customers"]:
    g = db.select_graph(graph_name(c["id"]))
    n_items = sum(len(o["items"]) for o in c["orders"])
    got = g.ro_query("MATCH (:Person {me:true})-[:PLACED]->(:Order)-[:CONTAINS]->(i:Item) RETURN count(i)").result_set[0][0]
    assert got == n_items, (c["name"], got, n_items)
    gifts = sum(1 for o in c["orders"] for i in o["items"] if i["gift_for"])
    assert g.ro_query("MATCH (:Item)-[f:FOR]->(:Person) RETURN count(f)").result_set[0][0] == gifts

# Alice: exactly one Chloe node; the jacket is in S and not yet a gift; no size for Alice
alice = db.select_graph(graph_name(1))
q = lambda s: alice.ro_query(s).result_set  # noqa: E731
assert q("MATCH (p:Person {name:'Chloe'}) RETURN count(p)") == [[1]]
assert q("MATCH (i:Item {name:'Denim Jacket'}) OPTIONAL MATCH (i)-[f:FOR]->() RETURN i.size, count(f)") == [["S", 0]]
assert q("MATCH (:Person {me:true})-[r:WEARS_SIZE]->() RETURN count(r)") == [[0]]
assert q("MATCH ()-[r]->() WHERE r.src = 'chat' RETURN count(r)") == [[0]]

# the reader login, through the Python client (it sends INFO when it connects)
ro = reader_db()
assert ro.select_graph(graph_name(1)).ro_query("MATCH (p:Person {me:true}) RETURN p.name", timeout=1000).result_set == [["Alice"]]
assert ro.select_graph(CATALOG).ro_query("MATCH (p:Product) RETURN count(p)", timeout=1000).result_set[0][0] > 0


def refused(fn, what):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return str(e)
    raise AssertionError(f"reader login could {what}")


refused(lambda: ro.select_graph(graph_name(1)).query("CREATE (:X)"), "write")
refused(lambda: ro.list_graphs(), "list every customer graph")
db.select_graph("scratch_other").query("CREATE (:X)")
refused(lambda: ro.select_graph("scratch_other").ro_query("MATCH (n) RETURN n"), "read a graph that is not user_c* or the catalog")
db.select_graph("scratch_other").delete()
print("OK: catalog and customers 1-4 loaded; reader reads user_c* and the catalog; "
      "it cannot write, list graphs, or read other graphs")
