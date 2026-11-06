"""Read-only export of Liz's 'network' graph from FalkorDB Cloud to data/private/ (gitignored)."""
import json, os, sys
from urllib.parse import urlparse
from dotenv import dotenv_values
from falkordb import FalkorDB

url = dotenv_values(os.path.expanduser("~/github/personal-brain/.env")).get("FALKORDB_URL", "")
u = urlparse(url)
db = FalkorDB(host=u.hostname, port=u.port or 6379, username=u.username or None, password=u.password or None,
              ssl=u.scheme in ("rediss", "falkors"))
g = db.select_graph("network")
def page(q, size=5000):
    rows, skip = [], 0
    while True:
        batch = g.ro_query(f"{q} SKIP {skip} LIMIT {size}").result_set
        rows += batch; skip += size
        if len(batch) < size: return rows
nodes = page("MATCH (n) RETURN id(n), labels(n), properties(n) ORDER BY id(n)")
edges = page("MATCH (a)-[r]->(b) RETURN id(a), type(r), id(b), properties(r) ORDER BY id(r)")
json.dump({"nodes": nodes, "edges": edges}, open("data/private/network_raw.json", "w"))
print("exported", len(nodes), "nodes,", len(edges), "edges")
