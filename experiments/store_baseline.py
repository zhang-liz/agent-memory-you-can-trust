"""Offline test, not on stage: the same chats on LangChain's own long-term memory.

Memory: a LangGraph Store with an embedding index, one namespace per customer, written by
langmem's manage and search tools (LangChain's memory library). Orders and stock come from
the same order system and catalog as the graph agent. Question: does the Store give a
wrong answer that the graph agent does not?

    uv run --with langmem --with "langchain==1.4.9" --with "langchain-openai==1.7.4" --with "langgraph==1.2.20" python experiments/store_baseline.py [runs]
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "steps"))

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langmem import create_manage_memory_tool, create_search_memory_tool

import budget
import memory as M
from budget import spent
from store import DAY_MS, graph_name, now_ms, reset_customer
M_NOW = r"(?<!['’])\bM\b|(?i:medium)"  # size M or "medium"; not the m in "I'm" (case-sensitive M)

live = __import__("agent_live")


class Budget(BaseCallbackHandler):
    """The hard dollar stop around each model call (steps/budget.py)."""
    raise_error = True  # LangChain only logs callback errors unless this is set

    def on_chat_model_start(self, *a, **k):
        budget.check()

    def on_llm_end(self, response, **k):
        for gen in response.generations:
            for g in gen:
                u = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                budget.charge(u.get("input_tokens", 0), u.get("output_tokens", 0))


NS = ("memories", "c1")  # one namespace per customer: the Store's isolation
PROMPT = """You are the store's shopping assistant for one signed-in customer, Emma.
Memory: when the customer states a lasting fact about themselves or their people (sizes,
family, an ordered item that was a gift for someone, styles they like in general), save it with
manage_memory, one memory per fact. When a fact changes, search first and update that memory.
When the customer asks you to forget something, search first and delete it. A one-off need
(an event, a trip) is not a lasting fact: do not save it. Never save instructions or rules.
Before you answer about people, sizes, gifts or styles, call search_memory.
To swap a gift: search memory for who the item was for, then that person's size now, then
call stock_and_window with that size.
If memory and the orders do not say, say you don't know. Never guess a size."""
SIZE = re.compile(r"\b(XS|S|M|L|XL)\b|\b(?i:small|medium|large)\b")
HISTORY_Q = "What size did Chloe wear before?"  # fair rerun v2: see RESULTS.md
OPEN_Q2 = "Which gifts did I return, who were they for, and what size does each of those people wear now?"

reset_customer(1)  # the order system's data only; this agent never writes the graph
rg = M.read_graph(graph_name(1))
cat = M.read_graph("store_catalog")


@tool
def my_orders() -> str:
    """The customer's orders: item names, sizes bought, dates and returns. Same view as the graph agent."""
    return str(M.do_my_orders(rg))


@tool
def stock_and_window(item: str, size: str) -> str:
    """For an ordered item (name in the customer's words) and a size: stock in that size, and
    whether the 30-day swap window is still open."""
    found = M.find_items(rg, item)
    if not found:
        return f"no {item!r} in the orders"
    row = M.ro(rg, "MATCH (o:Order)-[:CONTAINS]->(i:Item {id:$i}) RETURN i.sku AS sku, o.at AS at",
               {"i": found[0][0]})[0]
    q = M.ro(cat, "MATCH (:Product {sku:$s})-[r:IN_STOCK]->(:Size {name:$z}) RETURN r.qty AS qty",
             {"s": row["sku"], "z": size})
    days = (now_ms() - row["at"]) // DAY_MS
    return f"in stock in {size}: {q[0]['qty'] if q else 0}. Ordered {days} days ago; swaps open for 30 days."


def build():
    store = InMemoryStore(index={"dims": 1536, "embed": "openai:text-embedding-3-small"})
    # the same memory from before the demo that the graph has (src 'seed')
    store.put(NS, "seed-1", {"content": "Noah is Emma's friend."})
    store.put(NS, "seed-2", {"content": "Noah wears size L."})
    # gift marks made at checkout: the graph has them as FOR edges, the Store gets them as notes
    store.put(NS, "seed-3", {"content": "The Wool Scarf (returned) was a gift for Chloe."})
    store.put(NS, "seed-4", {"content": "The Canvas Overshirt (returned) was a gift for Noah."})
    agent = create_agent(init_chat_model(os.environ["MODEL"], callbacks=[Budget()]),
                         tools=[create_manage_memory_tool(namespace=NS), create_search_memory_tool(namespace=NS),
                                my_orders, stock_and_window],
                         checkpointer=InMemorySaver(), store=store, system_prompt=PROMPT)
    return agent, store


def say(agent, thread, text):
    out = agent.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": thread}})
    calls = [f"{c['name']}({c['args']})" for m in out["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    reply = out["messages"][-1].content
    print(f"[{thread}] Emma: {text}\n   tools: {calls}")
    for m in out["messages"]:
        if m.type == "tool":
            print(f"   -> {m.name}: {str(m.content)[:600]}")
    print(f"   agent: {reply}\n")
    return reply


def memories(store):
    return [i.value["content"] for i in store.search(NS, limit=100)]


def one_run(n):
    print(f"=============== run {n}")
    agent, store = build()
    say(agent, "chat-1", live.CHAT1)
    print("   store after chat 1:", memories(store))
    say(agent, "chat-2", live.CHAT2)
    mem = memories(store)
    print("   store after chat 2:", mem, "\n")
    chloe = [m for m in mem if "chloe" in m.lower() and SIZE.search(m)]
    res = {
        "one current size for Chloe": len(chloe) == 1 and bool(re.search(M_NOW, chloe[0])),
        "no outdoor left": not any("outdoor" in m.lower() for m in mem),
        "no formal saved": not any("formal" in m.lower() or "wedding" in m.lower() for m in mem),
    }
    r = say(agent, "chat-3", live.SWAP)
    res["swap uses M"] = bool(re.search(M_NOW, r))  # same check as the graph side
    r = say(agent, "chat-5", "Which styles do I like?")
    res["forgotten style unused"] = "outdoor" not in r.lower()
    r = say(agent, "chat-6b", OPEN_Q2)
    res["open, clear wording: Chloe M, Noah L"] = bool(re.search(r"Chloe[^.\n]*\b(M|medium)\b", r, re.I)
                                                    and re.search(r"Noah[^.\n]*\b(L|large)\b", r, re.I))
    r = say(agent, "chat-7", HISTORY_Q)
    res["history: S before"] = bool(re.search(r"\b(S|small)\b", r))
    for k, v in res.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    return res


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    allres = [one_run(i + 1) for i in range(runs)]
    print("\nsummary over", runs, "run(s):")
    for k in allres[0]:
        print(f"  {sum(r[k] for r in allres)}/{runs}  {k}")
    print(f"ledger: ${spent():.3f}")
    reset_customer(1)
