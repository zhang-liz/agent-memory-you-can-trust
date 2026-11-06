"""Steps 2-3 without an LLM: call the tools directly, the way the agent would."""
import time
from memory import make_tools, graph_for

uid = "alice"
graph_for(uid).query("MATCH (n) WHERE NOT n:Checkpoint AND NOT n:Blob AND NOT n:Write DETACH DELETE n")
remember, intro_path = make_tools(uid)
for s, r, o in [("Alice", "KNOWS", "Ravi"), ("Ravi", "KNOWS", "Mei"), ("Mei", "WORKS_AT", "GraphCo"),
                ("Ravi", "KNOWS", "Mei")]:  # last line repeats: MERGE keeps one Mei node
    remember.invoke({"subject": s, "relation": r, "obj": o})
print("Mei nodes:", graph_for(uid).query("MATCH (p:Person {name:'Mei'}) RETURN count(p)"))
t = time.perf_counter(); print("path:", intro_path.invoke({"me": "Alice", "company": "GraphCo"}))
print(f"3-hop ms: {(time.perf_counter()-t)*1000:.2f}")
remember.invoke({"subject": "Mei", "relation": "WORKS_AT", "obj": "OtherCo"})  # job change
print("after job change:", intro_path.invoke({"me": "Alice", "company": "GraphCo"}))
print("history:", graph_for(uid).query("MATCH (:Person {name:'Mei'})-[w:WORKS_AT]->(c) RETURN c.name, w.since, w.until"))
