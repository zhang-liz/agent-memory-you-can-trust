"""Step 9: a supervisor and a returns subagent for one customer. One writer per record:
only the supervisor can stage; the returns subagent only reads; one promote step writes the facts.

No model: scripted fake models make the tool calls, so this checks the wiring, not behavior.
    uv run python steps/5_multi_agent.py
"""
import json
from types import SimpleNamespace

from openai.types.chat import ChatCompletionMessage

import memory as M
from agent import READ_TOOLS, WRITE_TOOLS, Agent, chat
from store import admin_db, graph_name, load_customer, now_ms
from store_data import customer


def build_team(customer_id: int, supervisor_model, returns_model):
    """Both agents get the same customer id from the login, so both use only that customer's graph."""
    returns_agent = Agent(customer_id, returns_model, tools=READ_TOOLS)  # read only

    def returns(turn, task: str) -> str:
        """Hand a return or swap question to the returns agent. It reads; it never stages or writes memory."""
        return dict(returns_agent.turn(f"{turn.chat_id}-returns", task))["reply"]

    supervisor = Agent(customer_id, supervisor_model, tools=WRITE_TOOLS + [returns])  # the only stager
    return supervisor, returns_agent, READ_TOOLS


def fake(*script):
    """A scripted model client: each call returns the next item, a (tool name, args) pair or a closing text."""
    items = iter(script)

    def create(**kw):
        item = next(items)
        calls = None if isinstance(item, str) else [{"id": f"c{len(script)}", "type": "function",
                                                    "function": {"name": item[0], "arguments": json.dumps(item[1])}}]
        reply = ChatCompletionMessage(role="assistant", content=item if calls is None else None, tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)], usage=None)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


if __name__ == "__main__":
    ME, OTHER = 999_997, 999_996
    db = admin_db()
    for cid, base in ((ME, 1), (OTHER, 2)):
        if graph_name(cid) in db.list_graphs():
            db.select_graph(graph_name(cid)).delete()
        load_customer(db, {**customer(base), "id": cid})
    g = db.select_graph(graph_name(ME))
    t = now_ms()
    M.save(g, "family", "Chloe", "sister", "My sister Chloe", ts=t)
    M.save(g, "size", "Chloe", "M", "Chloe is a medium", ts=t + 1)
    M.save(g, "gift", "Chloe", "denim jacket", "The denim jacket was a gift for Chloe", ts=t + 2)
    other_before = db.select_graph(graph_name(OTHER)).ro_query("MATCH (n) RETURN count(n)").result_set
    try:
        sup = fake(("save_size", {"person": "Noah", "size": "XL", "quote": "Noah wears an XL now"}),
                   ("returns", {"task": "Can she swap the denim jacket, item i1?"}),
                   "Yes, swap to M.")
        sub = fake(("swap_options", {"item": "denim jacket"}),
                   "Chloe wears M now and M is in stock: swap is fine.")
        supervisor, returns_agent, reads = build_team(ME, sup, sub)
        chat(supervisor, "team-1", "Noah wears an XL now. Can I swap the jacket I bought my sister for her size?")
        tool_out = [data for step, data in supervisor.steps if step == "tool result"]
        print("tool replies (staging, then the returns agent):", tool_out)
        sub_tools = {t.__name__ for t in reads}
        write_names = {"save_size", "save_family", "like_style", "forget_style", "mark_gift"}
        assert not sub_tools & write_names, "the returns agent has no write tool"
        assert not {t.__name__ for t in returns_agent.tools} & write_names, "the returns agent has no write tool"
        swap_rows = [r for q, rows in M.QUERY_LOG for r in rows if "their_size" in r]
        assert swap_rows and swap_rows[0]["their_size"] == "M" and swap_rows[0]["gift_for"] == "Chloe", swap_rows
        assert db.select_graph(graph_name(OTHER)).ro_query("MATCH (n) RETURN count(n)").result_set == other_before
        # the supervisor staged Noah's size; the promote step wrote it after the turn, with its quote
        noah = g.ro_query("""MATCH (:Person {name:'Noah'})-[r:WEARS_SIZE {current:true}]->(z), (c:Candidate)
                             WHERE c.id = r.cand RETURN z.name, r.quote, r.thread, c.status""").result_set
        assert noah == [["XL", "Noah wears an XL now", "team-1", "promoted"]], noah
        assert g.ro_query("MATCH ()-[r]->() WHERE r.src = 'chat' AND r.cand IS NULL RETURN count(r)").result_set \
            == [[0]], "every chat fact came through promote"
        assert g.ro_query("MATCH (c:Candidate) WHERE c.status IN ['staged', 'failed'] RETURN count(c)").result_set \
            == [[0]]
        print("returns agent tools:", sorted(sub_tools))
        print("OK: only the supervisor stages; promote is the one writer; the returns agent read Emma's graph only")
    finally:
        for cid in (ME, OTHER):
            db.select_graph(graph_name(cid)).delete()
