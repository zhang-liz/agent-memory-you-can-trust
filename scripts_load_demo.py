"""Load data/private/network_demo.json (fake names) into graph user_<uid> on the local FalkorDB.

Maps the export to the demo schema: CONNECTED becomes KNOWS (first-degree contacts),
WORKED_AT becomes WORKS_AT with since/until, so the agent's own tools read the same edges.
    uv run python scripts_load_demo.py liz
"""
import collections
import json
import sys

import falkordb

uid = sys.argv[1] if len(sys.argv) > 1 else "liz"
assert uid.isalnum()
d = json.load(open("data/private/network_demo.json"))
db = falkordb.FalkorDB(host="localhost", port=6379)
name = f"user_{uid}"
if name in db.list_graphs():
    db.select_graph(name).delete()
g = db.select_graph(name)

by_label = collections.defaultdict(list)
for k, labels, props in d["nodes"]:
    label = "Person" if labels[0] == "Me" else labels[0]  # the user is a Person too
    p = {kk: v for kk, v in props.items() if v is not None and not isinstance(v, (dict, list)) or isinstance(v, list) and all(isinstance(x, (str, int, float)) for x in v)}
    p["_k"] = k
    if labels[0] == "Me":
        p["me"] = True
    by_label[label].append(p)
for label, rows in by_label.items():
    g.query(f"CREATE INDEX FOR (n:{label}) ON (n._k)")
    g.query(f"CREATE INDEX FOR (n:{label}) ON (n.name)")
    for i in range(0, len(rows), 2000):
        g.query(f"UNWIND $rows AS r CREATE (n:{label}) SET n = r", {"rows": rows[i:i + 2000]})

kind = {k: ("Person" if labels[0] == "Me" else labels[0]) for k, labels, _ in d["nodes"]}
by_type = collections.defaultdict(list)
for a, t, b, props in d["edges"]:
    if t == "CONNECTED":
        t, props = "KNOWS", {"since": props.get("on")}
    elif t == "WORKED_AT":
        props = {"since": props.get("start"), "title": props.get("title"),
                 **({} if props.get("current") else {"until": props.get("end") or "unknown"})}
        t = "WORKS_AT"
    props = {k: v for k, v in props.items() if v is not None}
    by_type[(t, kind[a], kind[b])].append({"a": a, "b": b, "p": props})
for (t, la, lb), rows in by_type.items():
    for i in range(0, len(rows), 5000):
        g.query(f"UNWIND $rows AS r MATCH (a:{la} {{_k: r.a}}), (b:{lb} {{_k: r.b}}) "
                f"CREATE (a)-[e:{t}]->(b) SET e = r.p", {"rows": rows[i:i + 5000]})

n = g.ro_query("MATCH (n) RETURN count(n)").result_set[0][0]
e = g.ro_query("MATCH ()-[r]->() RETURN count(r)").result_set[0][0]
print(f"{name}: {n} nodes, {e} edges")
