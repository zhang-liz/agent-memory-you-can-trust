"""Step 9: a supervisor and a returns subagent for one customer. One writer per record:
only the supervisor can stage; the returns subagent only reads; one promote step writes the facts.

No model: scripted fake models make the tool calls, so this checks the wiring, not behavior.
    uv run python steps/5_multi_agent.py
"""
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_falkordb.checkpoint import FalkorDBSaver

import memory as M
from store import ADMIN, HOST, PORT, admin_db, graph_name, load_customer, now_ms
from store_data import customer


def build_team(customer_id: int, supervisor_model, returns_model, qa_model):
    """Both agents get the same customer id from the login, so both use only that customer's graph."""
    writes, reads = M.make_tools(customer_id, qa_model)  # writes = the staging tools
    returns_agent = create_agent(returns_model, tools=reads)          # read only

    @tool
    def returns(task: str) -> str:
        """Hand a return or swap question to the returns agent. It reads; it never stages or writes memory."""
        return returns_agent.invoke({"messages": [("user", task)]})["messages"][-1].content

    saver = FalkorDBSaver(host=HOST, port=PORT, database=graph_name(customer_id), **ADMIN)
    supervisor = create_agent(supervisor_model, tools=writes + [returns], checkpointer=saver,  # the only stager
                              middleware=[M.promote_after_turn(customer_id, saver)])  # the one writer of facts
    return supervisor, returns_agent, reads


class Fake(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):  # scripted replies; no need to pick from the tools
        return self


def call(name, args, i):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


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
        sup = Fake(messages=iter([call("save_size", {"person": "Noah", "size": "XL",
                                                     "quote": "Noah wears an XL now"}, 0),
                                  call("returns", {"task": "Can she swap the denim jacket, item i1?"}, 1),
                                  AIMessage("Yes, swap to M.")]))
        sub = Fake(messages=iter([call("swap_options", {"item": "denim jacket"}, 2),
                                  AIMessage("Chloe wears M now and M is in stock: swap is fine.")]))
        supervisor, returns_agent, reads = build_team(ME, sup, sub, Fake(messages=iter([])))
        out = supervisor.invoke({"messages": [("user", "Noah wears an XL now. Can I swap the jacket I bought my "
                                                       "sister for her size?")]},
                                {"configurable": {"thread_id": "team-1"}})
        tool_out = [m.content for m in out["messages"] if m.type == "tool"]
        print("tool replies (staging, then the returns agent):", tool_out)
        sub_tools = {t.name for t in reads}
        write_names = {"save_size", "save_family", "like_style", "forget_style", "mark_gift"}
        assert not sub_tools & write_names, "the returns agent has no write tool"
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
        print("OK: only the supervisor stages; promote is the one writer; the returns agent read Alice's graph only")
    finally:
        for cid in (ME, OTHER):
            db.select_graph(graph_name(cid)).delete()
