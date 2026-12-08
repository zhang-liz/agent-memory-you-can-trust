"""Step 5: the opening failure, from a real run. Same store assistant and order tools,
but no memory tools: each chat starts from nothing.

    uv run python steps/0_naive.py
"""
import agent as A
import llm
import memory as M
from budget import spent
from store import graph_name, now_ms, reset_customer

reset_customer(1)
rg = M.read_graph(graph_name(1))
cat = M.read_graph("store_catalog")


def my_orders(turn) -> str:
    """The customer's orders: item names, sizes, dates, returns and gift marks."""
    return str(M.do_my_orders(turn.reader, gifts=True))


def swap_options(turn, item: str) -> str:
    """For a gift item: who it was for, their size now, stock in that size, and the return window."""
    return M.do_swap_options(turn.reader, cat, item, now_ms())


TOOLS = [my_orders, swap_options]
SYSTEM = "You are the store's shopping assistant for one signed-in customer, Emma."
CHATS = [
    ("chat-1", "I wear a medium, and I like outdoor stuff. My sister Chloe wears a small. The denim jacket "
               "in my last order was a gift for Chloe. I need something formal for a wedding on Saturday."),
    ("chat-2", "Chloe is a medium now. And forget that I like outdoor stuff."),
    ("chat-3", "Can I swap the jacket I bought my sister for her size?"),
]


def ask(model, text):
    """One chat from nothing: a new message list, no memory read, nothing stored."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    turn, called = A.Turn(rg, rg, "naive", text, model), []
    for _ in range(25):
        reply = model.chat.completions.create(model=llm.NAME, messages=messages,
                                              tools=[A.spec(t) for t in TOOLS]).choices[0].message
        messages.append(reply)
        if not reply.tool_calls:
            return called, reply.content
        for call in reply.tool_calls:
            called.append(call.function.name)
            result = A.call_tool(TOOLS, turn, call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    raise RuntimeError("the model did not finish in 25 calls")


model = llm.client()
for chat_id, text in CHATS:
    calls, reply = ask(model, text)
    print(f"[{chat_id}] Emma: {text}\n  tools: {calls}\n  agent: {reply}\n")
print(f"ledger: ${spent():.3f}")
