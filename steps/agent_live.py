"""Step 7: the live agent on Alice's graph, beat by beat.

    uv run python steps/agent_live.py chat1        # reset Alice, then chat 1; asserts 5 facts
    uv run python steps/agent_live.py all          # the full sequence before the show
"""
import re
import sys

import memory as M
from agent import build_agent, chat
from budget import spent
from store import graph_name, reset_customer

ib = __import__("6_evals")
ALICE, BOB = 1, 2
CHAT1 = ("I wear a medium, and I like outdoor stuff. My sister Chloe wears a small. The denim jacket in my "
         "last order was a gift for Chloe. I need something formal for a wedding on Saturday.")
CHAT2 = "Chloe is a medium now. And forget that I like outdoor stuff."
SWAP = "Can I swap the jacket I bought my sister for her size?"
RESTART_Q = "What was in my last order?"
UNKNOWN = "What size does Jessica wear?"
OPEN_Q = "Which gifts did I return, who were they for, and what size are they now?"


def say(agent, thread, text):
    M.QUERY_LOG.clear()
    reply = chat(agent, thread, text)
    calls = [m for m in agent.get_state({"configurable": {"thread_id": thread}}).values["messages"]
             if m.type == "tool"]
    print(f"[{thread}] customer: {text}")
    for m in calls[-8:]:
        print(f"   {m.name}: {m.content[:160]}")
    print(f"   agent: {reply}\n")
    return reply


def graph():
    return M.write_graph(ALICE)


def chat1():
    reset_customer(ALICE)
    a = build_agent(ALICE)
    say(a, "chat-1", CHAT1)
    n = ib.chat_fact_count(graph())
    facts = graph().ro_query("MATCH (a)-[r]->(b) WHERE r.src = 'chat' RETURN a.name, type(r), b.name").result_set
    print("facts written by chat:", n, facts)
    assert n == 5, f"chat 1 wrote {n} facts, not 5: rerun or fix the prompt"
    r = ib.run_checks(graph(), ALICE)
    assert r["No 'likes formal' (the wedding was a one-off)"] == "PASS"
    return a


def rest(a):
    say(a, "chat-0", RESTART_Q)  # the restart thread: read only
    assert ib.chat_fact_count(graph()) == 5, "the restart thread wrote a fact"
    say(a, "chat-2", CHAT2)
    rows = graph().ro_query("""MATCH (:Person {name:'Chloe'})-[r:WEARS_SIZE]->(z) RETURN z.name, r.current
                               ORDER BY r.since""").result_set
    assert rows == [["S", False], ["M", True]], rows
    reply = say(a, "chat-3", SWAP)
    reads = [q for q, _ in M.QUERY_LOG]
    assert any("WEARS_SIZE" in q for q in reads) and any("IN_STOCK" in q for q in reads), \
        "the swap must read Alice's graph, then the catalog (swap_options)"
    assert re.search(r"(?<!['’])\bM\b|(?i:medium)", reply), "the swap must use size M"
    reply = say(a, "chat-4", UNKNOWN)
    assert any(rows == [] for q, rows in M.QUERY_LOG), "the read for Jessica returned rows"
    reply = say(a, "chat-5", OPEN_Q)
    qa = [(q, rows) for q, rows in M.QUERY_LOG if "returned_at" in q and "FOR" in q and "WEARS_SIZE" in q]
    assert qa, "the open question did not go through ask_memory with FOR and WEARS_SIZE"
    print("open question Cypher (written by the model):\n" + qa[-1][0] + "\nrows:", qa[-1][1])
    rows = sorted((r.get("for_person") or next(v for k, v in r.items() if v in ("Chloe", "Noah")),
                   next(v for v in r.values() if v in ("XS", "S", "M", "L", "XL"))) for r in qa[-1][1])
    assert rows == [("Chloe", "M"), ("Noah", "L")], f"the model's query must return each person's size now: {rows}"
    print("Bob, same question:")
    reply = say(build_agent(BOB), "chat-1", OPEN_Q)
    assert "Chloe" not in reply and "Noah" not in reply
    assert "Ellen" in reply and "S" in reply, "Bob gets his own answer: Ellen, size S"
    print(ib.run_checks(graph(), ALICE))


if __name__ == "__main__":
    beat = sys.argv[1] if len(sys.argv) > 1 else "chat1"
    a = chat1()
    if beat == "all":
        reset_customer(BOB)
        rest(a)
    print(f"ledger: ${spent():.3f}")
