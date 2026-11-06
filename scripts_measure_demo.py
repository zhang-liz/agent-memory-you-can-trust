"""Measure stage numbers on user_<uid>. Prints counts, timings and fake names only."""
import json, sys, time
import falkordb, tiktoken
uid = sys.argv[1] if len(sys.argv) > 1 else "liz"
g = falkordb.FalkorDB(host="localhost", port=6379).select_graph(f"user_{uid}")
res = {"measured_at": time.strftime("%Y-%m-%d %H:%M %Z"), "graph": f"user_{uid}"}
# Whole network as text, one short line per edge (same method as personal-brain-slides/sources/measure.py)
rows, page = [], 5000  # the server caps one result set (RESULTSET_SIZE), so page through it
while True:
    chunk = g.ro_query("MATCH (a)-[r]->(b) RETURN coalesce(a.name,''), type(r), coalesce(b.name,'') "
                       "ORDER BY id(r) SKIP $s LIMIT $l", {"s": len(rows), "l": page}).result_set
    rows += chunk
    if len(chunk) < page:
        break
res["edge_lines"] = len(rows)
text = "\n".join(f"{a} {t} {b}" for a, t, b in rows)
res["whole_network_tokens_o200k"] = len(tiktoken.get_encoding("o200k_base").encode(text, disallowed_special=()))
# Company with the most current employees 1-2 hops from the user
# Pick the company by first-degree contacts only (the 2-hop version of this scan timed out)
q_top = ("MATCH (m:Person {me:true})-[:KNOWS]-(x:Person)-[w:WORKS_AT]->(c:Company) WHERE w.until IS NULL "
         "RETURN c.name, count(DISTINCT x) AS n ORDER BY n DESC LIMIT 1")
company, n = g.ro_query(q_top).result_set[0]
q = ("MATCH p=(m:Person {me:true})-[:KNOWS*1..2]-(x:Person)-[w:WORKS_AT]->(:Company {name:$c}) "
     "WHERE w.until IS NULL RETURN [n IN nodes(p) | n.name] AS path LIMIT 5")
g.ro_query(q, {"c": company})
runs, out = [], None
for _ in range(3):
    r = g.ro_query(q, {"c": company}); runs.append(round(r.run_time_ms, 2)); out = r.result_set
answer = "\n".join(" -> ".join(map(str, row[0])) for row in out)
res["intro"] = {"company": company, "reachable_current_employees": n, "ms_runs": runs,
                "answer_tokens_o200k": len(tiktoken.get_encoding("o200k_base").encode(answer))}
res["itziar_romano_nodes"] = g.ro_query("MATCH (p:Person {name:'Itziar Romano'}) RETURN count(p)").result_set[0][0]
json.dump(res, open("results_demo_measure.json", "w"), indent=1)
print(json.dumps(res, indent=1))
