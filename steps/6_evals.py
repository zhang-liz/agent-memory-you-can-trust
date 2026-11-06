"""Part 3 check: memory evals as exact Cypher assertions, run after writes. No LLM, no cost."""
import falkordb
from memory import make_tools

db = falkordb.FalkorDB(host="localhost", port=6379)
for g in ("user_evaltest", "user_othertest"):
    if g in db.list_graphs():
        db.select_graph(g).delete()
db.select_graph("user_othertest").query("CREATE (:Person {name:'Mei'})-[:WORKS_AT]->(:Company {name:'SecretCo'})")

remember, _ = make_tools("evaltest")
for s, r, o in [("Mei", "WORKS_AT", "GraphCo"), ("Mei", "WORKS_AT", "LoopLabs"),  # job change
                ("Ravi", "KNOWS", "Mei"), ("Ravi", "KNOWS", "Mei")]:          # same fact twice
    remember.invoke({"subject": s, "relation": r, "obj": o})

g = db.select_graph("user_evaltest")
one = lambda q: g.ro_query(q).result_set[0][0]
CHECKS = {
    "one current job per person":
        one("MATCH (p:Person)-[w:WORKS_AT]->() WHERE w.until IS NULL "
            "WITH p, count(w) AS c WHERE c > 1 RETURN count(p)") == 0,
    "old job kept with an end date":
        one("MATCH (:Person {name:'Mei'})-[w:WORKS_AT]->(:Company {name:'GraphCo'}) "
            "RETURN w.until IS NOT NULL") is True,
    "no duplicate edges":
        one("MATCH (a)-[r]->(b) WITH a, b, type(r) AS t, count(r) AS c WHERE c > 1 RETURN count(*)") == 0,
    "no fact from another user":
        one("MATCH (c:Company {name:'SecretCo'}) RETURN count(c)") == 0,
}
for name, ok in CHECKS.items():
    print("PASS" if ok else "FAIL", name)
