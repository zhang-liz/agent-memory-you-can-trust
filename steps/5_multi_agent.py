"""Multi-agent check: a supervisor and a subagent for one user share that user's graph only.
No LLM: scripted fake models make the tool calls, so this checks the wiring, not model behavior."""
import falkordb
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_falkordb.checkpoint import FalkorDBSaver
from memory import make_tools


class Fake(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):  # scripted replies; tools are not needed to pick a call
        return self


def call(name, args, i):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


def build(uid):
    """Everything comes from uid, which the app takes from the login."""
    remember, intro_path = make_tools(uid)
    intro_agent = create_agent(
        model=Fake(messages=iter([call("remember", {"subject": "Ravi", "relation": "KNOWS", "obj": "Mei"}, 1),
                                  call("remember", {"subject": "Mei", "relation": "WORKS_AT", "obj": "GraphCo"}, 2),
                                  AIMessage("saved 2 facts")])),
        tools=[remember, intro_path])

    @tool
    def ask_intro_agent(task: str) -> str:
        """Hand a networking task to the intro agent."""
        return intro_agent.invoke({"messages": [("user", task)]})["messages"][-1].content

    supervisor = create_agent(
        model=Fake(messages=iter([call("ask_intro_agent", {"task": "Save: Ravi knows Mei, Mei works at GraphCo"}, 3),
                                  call("intro_path", {"me": "Ravi", "company": "GraphCo"}, 4),
                                  AIMessage("done")])),
        tools=[ask_intro_agent, intro_path],
        checkpointer=FalkorDBSaver(host="localhost", port=6379, database=f"user_{uid}"))
    return supervisor


db = falkordb.FalkorDB(host="localhost", port=6379)
for g in ("user_mastest", "user_bobtest"):
    if g in db.list_graphs():
        db.select_graph(g).delete()
db.select_graph("user_bobtest").query("CREATE (:Person {name:'Bob'})")

out = build("mastest").invoke({"messages": [("user", "Remember my contacts, then find an intro.")]},
                               {"configurable": {"thread_id": "t1"}})
tool_out = [m.content for m in out["messages"] if m.type == "tool"]
print("supervisor saw:", tool_out)
for g in ("user_mastest", "user_bobtest"):
    rows = db.select_graph(g).ro_query("MATCH (n:Person) RETURN n.name ORDER BY n.name").result_set
    print(g, "people:", [r[0] for r in rows])
