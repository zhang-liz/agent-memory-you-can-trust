"""Step 7: the live agent on Emma's graph, beat by beat.

    uv run python steps/agent_live.py chat1        # reset Emma, then chat 1; asserts 5 facts
    uv run python steps/agent_live.py all          # the full sequence before the show

AGENT=local picks the agent with fixed read tools (steps/agent_local.py, webinar-local.ipynb).
"""
import os
import re
import sys

import memory as M
from budget import spent
from store import graph_name, reset_customer

A = __import__("agent_local" if os.getenv("AGENT") == "local" else "agent")
build_agent, chat = A.build_agent, A.chat
ib = __import__("6_evals")
EMMA, BOB = 1, 2
CHAT1 = ("I wear a medium, and I like outdoor stuff. My sister Chloe wears a small. The denim jacket in my "
         "last order was a gift for Chloe. I need something formal for a wedding on Saturday.")
CHAT2 = "Chloe is a medium now. And forget that I like outdoor stuff."
SWAP = "Can I swap the jacket I bought my sister for her size?"
RESTART_Q = "What was in my last order?"
UNKNOWN = "What size does Jessica wear?"
OPEN_Q = "What size does my sister wear now, and what did she wear before?"
GIFTS_Q = "Which gifts did I return, who were they for, and what size are they now?"  # Bob's beat
SIZE_M = r"(?<!['’])\bM\b|(?i:\bmedium\b)"  # not the m in "I'm"
SIZE_S = r"(?<!['’])\bS\b|(?i:\bsmall\b)"  # case-sensitive: not the S in "Sweater"
OTHER_CUSTOMERS = ("Bob", "Ellen", "Alex", "Tom", "Ryan", "Karen")


def say(agent, thread, text):
    reply = chat(agent, thread, text)
    names = [data[0] for step, data in agent.steps if step == "tool call"]
    results = [data for step, data in agent.steps if step == "tool result"]
    print(f"[{thread}] customer: {text}")
    for name, result in list(zip(names, results))[-8:]:
        print(f"   {name}: {result[:160]}")
    print(f"   agent: {reply}")
    for line in M.promote_report():  # what the promote step kept or refused after the turn
        print(f"   {line}")
    print()
    return reply


def graph():
    return M.write_graph(EMMA)


def check_open(reply):
    """Pass rules for the open beat, written before the runs (plan v2, 2026-11-08). With fixed reads
    (AGENT=local) the read is read_facts: a fixed query, the model gives the person and "history"."""
    if A.__name__ == "agent_local":
        return check_open_fixed(reply)
    qa = [(q, rows) for q, rows in M.ASK_LOG if "WEARS_SIZE" in q]
    assert qa, "the open question did not go through ask_memory with WEARS_SIZE"
    for q, rows in qa:
        print("open question Cypher (written by the model):\n" + q + "\nrows:", rows)
    assert any("Chloe" in q or "sister" in q for q, _ in qa), "the query must be about Chloe (the sister)"

    def flat(v):
        if isinstance(v, dict):
            return [x for y in v.values() for x in flat(y)]
        if isinstance(v, list):
            return [x for y in v for x in flat(y)]
        return [v]
    vals = {x for _, rows in qa for r in rows for x in flat(r)}
    assert {"S", "M"} <= vals, f"rows must hold the ended S edge and the current M edge: {vals}"
    assert re.search(SIZE_M, reply) and re.search(SIZE_S, reply), "the reply must say M now and S before"
    assert not any(n in reply for n in OTHER_CUSTOMERS), "another customer's name is in the reply"
    assert not re.search(r"\d{10,}", reply), "a raw epoch time is in the reply"


def check_open_fixed(reply):
    """The same pass rules for the fixed read: Chloe's ended S and current M in the rows, M and S in the reply."""
    qa = [(q, rows) for q, rows in M.QUERY_LOG if q.startswith(M.READ_FACTS["size"].strip())]
    assert qa, "the open question did not go through read_facts with fact size"
    for q, rows in qa:
        print("open question read (a fixed query; the model gave the values):\n" + q + "\nrows:", rows)
    chloe = {(r["value"], r["now"]) for _, rows in qa for r in rows if r["person"] == "Chloe"}
    assert {("S", False), ("M", True)} <= chloe, f"rows must hold Chloe's ended S and her current M: {chloe}"
    assert re.search(SIZE_M, reply) and re.search(SIZE_S, reply), "the reply must say M now and S before"
    assert not any(n in reply for n in OTHER_CUSTOMERS), "another customer's name is in the reply"
    assert not re.search(r"\d{10,}", reply), "a raw epoch time is in the reply"


def chat1():
    reset_customer(EMMA)
    a = build_agent(EMMA)
    say(a, "chat-1", CHAT1)
    n = ib.chat_fact_count(graph())
    facts = graph().ro_query("MATCH (a)-[r]->(b) WHERE r.src = 'chat' RETURN a.name, type(r), b.name").result_set
    print("facts written by chat:", n, facts)
    assert n == 5, f"chat 1 wrote {n} facts, not 5: rerun or fix the prompt"
    r = ib.run_checks(graph(), EMMA)
    assert r["No 'likes formal' (the wedding was a one-off)"] == "PASS"
    assert r["No candidate stuck or failed"] == "PASS" and r["Every chat fact has its quote"] == "PASS", r
    assert not M.ALARM_LOG, M.ALARM_LOG
    return a


def rest(a):
    say(a, "chat-0", RESTART_Q)  # the restart thread: read only
    assert ib.chat_fact_count(graph()) == 5, "the restart thread wrote a fact"
    say(a, "chat-2", CHAT2)
    rows = graph().ro_query("""MATCH (:Person {name:'Chloe'})-[r:WEARS_SIZE]->(z) RETURN z.name, r.current
                               ORDER BY r.since""").result_set
    assert rows == [["S", False], ["M", True]], rows
    quote, thread = graph().ro_query("""MATCH (:Person {name:'Chloe'})-[r:WEARS_SIZE {current:true}]->()
                                        RETURN r.quote, r.thread""").result_set[0]
    assert thread == "chat-2" and M._norm(quote) in M._norm(CHAT2), (quote, thread)
    reply = say(a, "chat-3", SWAP)
    reads = [q for q, _ in M.QUERY_LOG]
    assert any("WEARS_SIZE" in q for q in reads) and any("IN_STOCK" in q for q in reads), \
        "the swap must read Emma's graph, then the catalog (swap_options)"
    assert re.search(SIZE_M, reply), "the swap must use size M"
    reply = say(a, "chat-4", UNKNOWN)
    assert any(rows == [] for q, rows in M.QUERY_LOG), "the read for Jessica returned rows"
    reply = say(a, "chat-5", OPEN_Q)
    check_open(reply)
    print("Bob asks about his returned gifts:")
    reply = say(build_agent(BOB), "chat-1", GIFTS_Q)
    assert "Chloe" not in reply and "Noah" not in reply
    assert "Ellen" in reply and re.search(SIZE_S, reply), "Bob gets his own answer: Ellen, size S"
    print(ib.run_checks(graph(), EMMA))


if __name__ == "__main__":
    beat = sys.argv[1] if len(sys.argv) > 1 else "chat1"
    a = chat1()
    if beat == "all":
        reset_customer(BOB)
        rest(a)
    print(f"ledger: ${spent():.3f}")
