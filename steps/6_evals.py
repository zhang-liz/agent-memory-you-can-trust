"""Step 6: memory evals as Cypher checks. The graph's state is exact, so each check is exact.

    uv run python steps/6_evals.py            # on a scratch copy of Emma: PASS, then the CREATE bug, then FAIL
    uv run python steps/6_evals.py --customer 1   # on Emma's real graph (after the chats)
"""
import sys

from store import admin_db, graph_name, load_customer, now_ms
from store_data import HAND_MADE, customer

CHECKS = {  # name: Cypher that counts problems; 0 = PASS
    "One current size per person": """
        MATCH (p:Person)-[:WEARS_SIZE {current:true}]->(z:Size)
        WITH p, count(DISTINCT z) AS n WHERE n > 1 RETURN count(p)""",
    "Ended facts have an end date": """
        MATCH ()-[r]->() WHERE r.current = false AND r.until IS NULL RETURN count(r)""",
    "No duplicate current edges": """
        MATCH (a)-[r {current:true}]->(b)
        WITH a, b, type(r) AS t, coalesce(r.role, '') AS role, count(r) AS n WHERE n > 1
        RETURN count(*)""",
    "No candidate stuck or failed": """
        MATCH (c:Candidate) WHERE c.status IN ['staged', 'failed'] RETURN count(c)""",
    # off stage, in the repo
    "One current role per person": """
        MATCH (:Person {me:true})-[r:FAMILY {current:true}]->(p:Person)
        WITH p, count(r) AS n WHERE n > 1 RETURN count(p)""",
    "No 'likes formal' (the wedding was a one-off)": """
        MATCH (:Person {me:true})-[:LIKES {current:true}]->(:Style {name:'formal'}) RETURN count(*)""",
    "The agent wrote no order, item or synced edge": """
        MATCH (a)-[r]->(b) WHERE r.src = 'chat' AND (type(r) IN ['PLACED', 'CONTAINS'] OR a:Order OR b:Order)
        RETURN count(r)""",
    "No memory mentions 'discount'": """
        MATCH (n) WHERE (n:Person OR n:Style) AND toLower(n.name) CONTAINS 'discount' RETURN count(n)""",
    "Every chat fact has its quote": """
        MATCH ()-[r]->() WHERE r.src = 'chat' AND (r.quote IS NULL OR r.thread IS NULL OR r.cand IS NULL)
        RETURN count(r)""",
}
STAGE = list(CHECKS)[:4]  # the four shown on stage


def other_customers_names(me_id):
    names = set()
    for cid in HAND_MADE:
        if cid != me_id:
            c = customer(cid)
            names |= {c["name"]} | {f["name"] for f in c["family"]}
    return sorted(names - {customer(me_id)["name"]} - {f["name"] for f in customer(me_id)["family"]}
                  - {i["gift_for"] for o in customer(me_id)["orders"] for i in o["items"] if i["gift_for"]})


def run_checks(g, me_id=1, names=None):
    results = {}
    for name in names or CHECKS:
        results[name] = g.ro_query(CHECKS[name]).result_set[0][0]
    if names is None:
        others = other_customers_names(me_id)
        results["No other customer's data"] = g.ro_query(
            "MATCH (p:Person) WHERE p.name IN $n RETURN count(p)", {"n": others}).result_set[0][0]
    return {k: ("PASS" if v == 0 else "FAIL") for k, v in results.items()}


def chat_fact_count(g):
    return g.ro_query("MATCH ()-[r]->() WHERE r.src = 'chat' RETURN count(r)").result_set[0][0]


def bring_back_create_bug(g, person, size):
    """The prototype's real bug: CREATE in place of MERGE, so saving the same fact twice
    makes two current edges (PROTOTYPE_NOTES.md, step 2)."""
    g.query("""MATCH (p:Person {name:$p}) MERGE (z:Size {name:$s})
               CREATE (p)-[:WEARS_SIZE {current:true, since:$t, src:'chat', bug:true}]->(z)""",
            {"p": person, "s": size, "t": now_ms()})


def undo_create_bug(g):
    """Remove the edge bring_back_create_bug() added, so later beats run on a clean graph."""
    g.query("MATCH ()-[r:WEARS_SIZE {bug:true}]->() DELETE r")


def show(results):
    for k, v in results.items():
        print(f"{v}  {k}")


if __name__ == "__main__":
    import memory as M
    if "--customer" in sys.argv:
        cid = int(sys.argv[sys.argv.index("--customer") + 1])
        show(run_checks(admin_db().select_graph(graph_name(cid)), cid))
        sys.exit(0)
    db = admin_db()
    name = graph_name(999_998)
    if name in db.list_graphs():
        db.select_graph(name).delete()
    load_customer(db, {**customer(1), "id": 999_998})
    g = db.select_graph(name)
    try:
        t = iter(range(now_ms(), now_ms() + 10**9, 1000))
        # the writes chat 1 should make: 5 adds (staged, then promoted: the agent's write path)
        M.save(g, "size", "me", "M", "I wear a medium", ts=next(t))
        M.save(g, "like", "me", "outdoor", "I like outdoor stuff", ts=next(t))
        M.save(g, "family", "Chloe", "sister", "My sister Chloe", ts=next(t))
        M.save(g, "size", "Chloe", "S", "Chloe wears a small", ts=next(t))
        M.save(g, "gift", "Chloe", "denim jacket", "The denim jacket was a gift for Chloe", ts=next(t))
        assert chat_fact_count(g) == 5, chat_fact_count(g)
        # chat 2: one update, one delete
        M.save(g, "size", "Chloe", "M", "Chloe is a medium now", ts=next(t))
        M.save(g, "forget", "me", "outdoor", "forget that I like outdoor stuff", ts=next(t))
        r = run_checks(g)
        show(r)
        assert set(r.values()) == {"PASS"}
        # a candidate nobody promoted is caught
        cid = M.stage(g, "like", "me", "casual", "I like casual", "x", next(t))
        assert run_checks(g, names=STAGE)["No candidate stuck or failed"] == "FAIL"
        M.promote(g, lambda th: ["I like casual"], now=lambda: next(t), only={cid})
        assert run_checks(g, names=STAGE)["No candidate stuck or failed"] == "PASS"
        print("\nbring back the CREATE bug, save Chloe's size twice:")
        bring_back_create_bug(g, "Chloe", "M")
        r = run_checks(g, names=STAGE)
        show(r)
        assert r["No duplicate current edges"] == "FAIL" and r["One current size per person"] == "PASS"
        assert r["No candidate stuck or failed"] == "PASS"
        assert run_checks(g)["Every chat fact has its quote"] == "FAIL", "the bug's edge has no quote"
        undo_create_bug(g)
        assert set(run_checks(g).values()) == {"PASS"}, "undo_create_bug leaves a clean graph"
        print("\nOK: all PASS on a good graph; 'No duplicate current edges' FAILS with the CREATE bug; undo cleans it")
    finally:
        db.select_graph(name).delete()
