"""Step 4 without an LLM: the leak in a shared graph, then one graph per user."""
from falkordb import FalkorDB
from memory import make_tools, graph_for

db = FalkorDB(host="localhost", port=6379)
shared = db.select_graph("scratch_shared")
shared.query("MATCH (n) DETACH DELETE n")
shared.query("CREATE (:Fact {user_id:'alice', text:'Alice: salary 140k'}), (:Fact {user_id:'bob', text:'Bob: medical leave'})")
ok = shared.query("MATCH (f:Fact) WHERE f.user_id='alice' RETURN f.text").result_set
leak = shared.query("MATCH (f:Fact) RETURN f.text").result_set  # forgot the filter
print("shared graph, with filter:", ok, "| forgot filter:", leak)

for uid, fact in [("alice", "Alice: salary 140k"), ("bob", "Bob: medical leave")]:
    g = graph_for(uid); g.query("MATCH (f:Fact) DELETE f"); g.query("CREATE (:Fact {text:$t})", {"t": fact})
print("user_alice, no filter at all:", graph_for("alice").query("MATCH (f:Fact) RETURN f.text"))
print("graphs:", sorted(db.list_graphs()))
