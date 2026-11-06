"""Step 1: threads survive a restart. Run twice: `write`, then `read` in a new process.
No LLM: a fake chat model stands in, so this checks the checkpointer only."""
import sys
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_falkordb.checkpoint import FalkorDBSaver

uid = "alice"
saver = FalkorDBSaver(host="localhost", port=6379, database=f"user_{uid}")
model = GenericFakeChatModel(messages=iter([AIMessage("Noted: you moved to Berlin.")]))
agent = create_agent(model=model, tools=[], checkpointer=saver)
cfg = {"configurable": {"thread_id": "t1"}}

if sys.argv[1] == "write":
    out = agent.invoke({"messages": [("user", "I moved to Berlin.")]}, cfg)
    print("wrote", len(out["messages"]), "messages")
else:
    state = agent.get_state(cfg)
    print("after restart:", [m.content for m in state.values["messages"]])
