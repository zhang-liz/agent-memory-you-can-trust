"""Memory tools on FalkorDBGraph. The app passes uid; the model never sees the graph name."""
from datetime import date
from typing import Literal
from langchain_core.tools import tool
from langchain_falkordb import FalkorDBGraph

Rel = Literal["KNOWS", "WORKS_AT", "LIVES_IN"]  # the tool schema is the ontology

def graph_for(uid: str) -> FalkorDBGraph:
    assert uid.isalnum(), "user ids: letters and digits only"
    return FalkorDBGraph(f"user_{uid}", host="localhost", port=6379)

def make_tools(uid: str):
    g = graph_for(uid)

    @tool
    def remember(subject: str, relation: Rel, obj: str) -> str:
        """Save one fact: subject -relation-> obj. Use exact names."""
        today = date.today().isoformat()
        if relation == "WORKS_AT":  # a job change ends the old job, it does not delete it
            g.query("MATCH (:Person {name:$s})-[r:WORKS_AT]->() WHERE r.until IS NULL "
                    "SET r.until = $d", {"s": subject, "d": today})
        label = "Person" if relation == "KNOWS" else ("Company" if relation == "WORKS_AT" else "Place")
        # MERGE the edge too, or saving the same fact twice makes two edges.
        # A current job is matched on until IS NULL, so an old job is never reused.
        cond = "WHERE r.until IS NULL" if relation == "WORKS_AT" else ""
        g.query(f"MERGE (a:Person {{name:$s}}) MERGE (b:{label} {{name:$o}}) "
                f"WITH a, b OPTIONAL MATCH (a)-[r:{relation}]->(b) {cond} "
                f"WITH a, b, r WHERE r IS NULL CREATE (a)-[:{relation} {{since:$d}}]->(b)",
                {"s": subject, "o": obj, "d": today})
        return f"saved {subject} {relation} {obj}"

    @tool
    def intro_path(me: str, company: str) -> list:
        """Who I know, or who they know, that works at company now (up to 3 hops)."""
        return g.query(
            "MATCH p=(m:Person {name:$me})-[:KNOWS*1..2]-(x:Person)-[w:WORKS_AT]->(:Company {name:$c}) "
            "WHERE w.until IS NULL RETURN [n IN nodes(p) | n.name] AS path LIMIT 5",
            {"me": me, "c": company})

    return [remember, intro_path]
