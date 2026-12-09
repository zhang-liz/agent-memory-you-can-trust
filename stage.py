"""The stage runner: one beat per command. It sends the customer's message to the agent with a
chat id and prints the reply, the Cypher each read ran, and the rows, then what the promote step
kept or refused after the turn (and an ALARM line if it left work undone). No times, no counts of
calls or tokens.

    uv run python stage.py prep | restart | chat1 | chat2 | swap | unknown | bob | open | count | delete | promote | evals | behavior

AGENT=local runs the agent with fixed read tools (steps/agent_local.py, as in webinar-local.ipynb).
"""
import datetime as dt
import os
import sys

sys.path.insert(0, "steps")
import memory as M  # noqa: E402
from store import admin_db, graph_name, reset_customer  # noqa: E402

A = __import__("agent_local" if os.getenv("AGENT") == "local" else "agent")
build_agent, chat = A.build_agent, A.chat

ev = __import__("6_evals")
live = __import__("agent_live")
EMMA, BOB = 1, 2


def cell(k, v):
    if k.endswith("_at") and isinstance(v, int):
        return dt.datetime.fromtimestamp(v / 1000).strftime("%b %d")
    return "" if v is None else str(v)


def table(rows):
    if not rows:
        print("   (no rows)")
        return
    cols = [c for c in rows[0] if c not in ("sku", "item_id", "id")]
    w = {c: max(len(c), *(len(cell(c, r.get(c))) for r in rows)) for c in cols}
    print("   " + "  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("   " + "  ".join(cell(c, r.get(c)).ljust(w[c]) for c in cols))


def memory():
    for line in M.promote_report():
        print("   " + line)


def turn(customer_id, thread, text):
    M.QUERY_LOG.clear()
    M.ASK_LOG.clear()
    M.PROMOTE_LOG.clear()
    M.ALARM_LOG.clear()
    print(f"\nCustomer: {text}")
    reply = chat(build_agent(customer_id), thread, text)
    print(f"Agent:    {reply}\n")
    for cypher, rows in M.QUERY_LOG:
        print("   " + cypher.replace("\n", "\n   "))
        table(rows)
        print()
    memory()
    return reply


def cypher(g, q):
    print("   " + q.strip().replace("\n", "\n   "))
    res = g.ro_query(q)
    table([dict(zip([h[1] for h in res.header], r)) for r in res.result_set])


beat = sys.argv[1] if len(sys.argv) > 1 else ""
emma = M.write_graph(EMMA)
if beat == "prep":  # before the show: reset Emma, real chat 1 (asserts 5 facts), the restart thread
    a = live.chat1()
    live.say(a, "chat-0", live.RESTART_Q)
    reset_customer(BOB)
elif beat == "restart":
    __import__("1_threads")
elif beat == "chat1":
    reset_customer(EMMA)
    turn(EMMA, "chat-1", live.CHAT1)
    cypher(emma, "MATCH (a)-[r]->(b) WHERE r.src = 'chat' RETURN a.name AS from, type(r) AS fact, b.name AS to")
    cypher(emma, "MATCH (:Person {me:true})-[r:LIKES]->(:Style {name:'formal'}) RETURN count(r) AS likes_formal")
elif beat == "chat2":
    turn(EMMA, "chat-2", live.CHAT2)
    cypher(emma, "MATCH (:Person {name:'Chloe'})-[r:WEARS_SIZE]->(z:Size) RETURN z.name AS size, r.current AS current, r.until AS until_at ORDER BY r.since")
elif beat == "swap":
    turn(EMMA, "chat-3", live.SWAP)
elif beat == "unknown":
    turn(EMMA, "chat-4", live.UNKNOWN)
elif beat == "bob":
    turn(BOB, "chat-1", live.GIFTS_Q)
elif beat == "open":
    reply = turn(EMMA, "chat-5", live.OPEN_Q)
    if "--check" in sys.argv:  # rehearsal and test runs only, never on stage
        live.check_open(reply)
        print("check: PASS")
elif beat == "count":
    names = admin_db().list_graphs()  # the admin login: the read-only login cannot list graphs
    print(f"customer graphs: {sum(n.startswith('user_c') for n in names):,}")
elif beat == "delete":
    db = admin_db()
    victim = graph_name(int(sys.argv[2]) if len(sys.argv) > 2 else 42)
    print(f"GRAPH.DELETE {victim}")
    if victim in db.list_graphs():  # a fresh database has only Emma, Bob and the catalog until the many-graphs load
        db.select_graph(victim).delete()
    turn(EMMA, "chat-6", live.SWAP)
elif beat == "promote":  # no model: the real bad call from a test run (PROTOTYPE_NOTES.md), staged as it came
    M.PROMOTE_LOG.clear()
    M.ALARM_LOG.clear()
    print('Replay: save_family(name="Chloe", role="friend", quote="Chloe is a medium now")')
    cid = M.stage(emma, "family", "Chloe", "friend", "Chloe is a medium now", "chat-2")
    try:  # the path a queue or cron job takes: read the stored chat, then promote
        M.promote(emma, M.chat_texts(emma), only={cid})  # this replay only: rehearsals don't stack
    except M.PromoteAlarm as e:
        M.ALARM_LOG.append(str(e))
    memory()
    print()
    cypher(emma, f"MATCH (c:Candidate {{id:'{cid}'}}) RETURN c.kind AS kind, c.person AS person, "
                  "c.value AS value, c.status AS status, c.reason AS reason")
elif beat == "evals":
    for k, v in ev.run_checks(emma, names=ev.STAGE).items():
        print(f"{v}  {k}")
    if "--break" in sys.argv:
        print("\nCREATE in place of MERGE, Chloe's size saved twice:")
        ev.bring_back_create_bug(emma, "Chloe", "M")
        for k, v in ev.run_checks(emma, names=ev.STAGE).items():
            print(f"{v}  {k}")
        ev.undo_create_bug(emma)  # later beats (behavior) run on a clean graph
elif beat == "behavior":  # 5 checks on the agent's replies; Emma's graph as the show left it
    sys.argv = ["7_behavior_evals.py", "--no-setup"]
    import runpy
    runpy.run_path("steps/7_behavior_evals.py", run_name="__main__")
else:
    print(__doc__)
