"""Step 5: the opening failure, from a real run. Same store assistant and order tools,
but no memory tools: each chat starts from nothing.

    uv run python steps/0_naive.py
"""
import os

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

import memory as M
from budget import Budget, spent
from store import graph_name, now_ms, reset_customer
from langchain.tools import tool

reset_customer(1)
rg = M.read_graph(graph_name(1))
cat = M.read_graph("store_catalog")


@tool
def my_orders() -> str:
    """The customer's orders: item ids, names, sizes, dates, returns and gift marks."""
    return str(M.do_my_orders(rg, gifts=True))


@tool
def swap_options(item_id: str) -> str:
    """For a gift item: who it was for, their size now, stock in that size, and the return window."""
    return M.do_swap_options(rg, cat, item_id, now_ms())


agent = create_agent(init_chat_model(os.environ["MODEL"], callbacks=[Budget()]),
                     tools=[my_orders, swap_options], checkpointer=InMemorySaver(),
                     system_prompt="You are the store's shopping assistant for one signed-in customer, Alice.")
CHATS = [
    ("chat-1", "I wear a medium, and I like outdoor stuff. My sister Chloe wears a small. The denim jacket "
               "in my last order was a gift for Chloe. I need something formal for a wedding on Saturday."),
    ("chat-2", "Chloe is a medium now. And forget that I like outdoor stuff."),
    ("chat-3", "Can I swap the jacket I bought my sister for her size?"),
]
for thread, text in CHATS:
    out = agent.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": thread}})
    calls = [c["name"] for m in out["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    print(f"[{thread}] Alice: {text}\n  tools: {calls}\n  agent: {out['messages'][-1].content}\n")
print(f"ledger: ${spent():.3f}")
