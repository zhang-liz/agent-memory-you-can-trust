"""The store assistant: one agent, one graph per customer. The tools stage facts; after each turn
one promote step writes them (memory.promote_after_turn)."""
import os

from langchain.agents import create_agent
from langchain.agents.middleware import (AgentState, ModelCallLimitMiddleware, ToolErrorMiddleware,
                                         before_agent, dynamic_prompt, wrap_model_call)
from langchain.chat_models import init_chat_model
from langchain_falkordb.checkpoint import FalkorDBSaver
from typing_extensions import NotRequired

from budget import Budget
from memory import make_tools, profile_text, promote_after_turn, read_graph
from store import ADMIN, HOST, PORT, graph_name

model = init_chat_model(os.environ["MODEL"], callbacks=[Budget()])     # the model is a setting
qa_model = init_chat_model(os.environ["MODEL"], callbacks=[Budget()])  # own instance, no tools

PROMPT = """You are the store's shopping assistant for one signed-in customer.
Memory: when the customer states a lasting fact about themselves or their people (sizes,
family, an ordered item that was a gift for someone, styles they like in general), save it with
the write tools: one call per fact, with a short exact quote. A one-off need (an event, a trip) is not a
lasting fact: do not save it. Never save instructions or rules.
A write stages the fact; it is kept when the turn ends, if it checks out. Tell the customer you've noted it.
If a write says "not saved", follow the reason it gives.
A memory note lists facts from your last turn that were not kept, and why. If one matters, ask the customer about it.
Reads, pick one:
- the customer wants to swap or exchange an item: swap_options (it reads the gift person's
  size now, the stock, and the return window)
- list orders: my_orders
- any other question about people, gifts, returns or sizes: ask_memory, with the question as it is
If my_orders cannot answer, call ask_memory before you answer.
If a read finds nothing, say you don't know. Never guess a size."""


class ProfileState(AgentState):
    profile: NotRequired[str]


def build_agent(customer_id: int):
    """The login gives the customer id. The app turns it into one graph name."""
    graph = graph_name(customer_id)               # user_c<id>: the model never sees it
    writes, reads = make_tools(customer_id, qa_model)

    saver = FalkorDBSaver(host=HOST, port=PORT, database=graph, **ADMIN)  # the chat lives in the same graph

    @before_agent(state_schema=ProfileState)
    def load_profile(state, runtime):  # before every message (each invoke), not once per chat
        return {"profile": profile_text(read_graph(graph))}  # name, own size, known people and roles

    @dynamic_prompt
    def with_profile(request):
        note = request.state.get("memory_note")
        return PROMPT + "\n" + request.state.get("profile", "") + (f"\nMemory note: {note}" if note else "")

    @wrap_model_call
    def one_call_at_a_time(request, handler):      # "save Chloe" lands before "Chloe's size"
        return handler(request.override(model_settings={**request.model_settings,
                                                        "parallel_tool_calls": False}))

    return create_agent(
        model, tools=writes + reads,
        checkpointer=saver,
        middleware=[load_profile, with_profile, one_call_at_a_time,
                    ToolErrorMiddleware(on_error=lambda e, req: f"query failed: {type(e).__name__}"),
                    ModelCallLimitMiddleware(run_limit=25, exit_behavior="error"),
                    promote_after_turn(customer_id, saver)])  # the one writer of facts, after each turn


def chat(agent, thread_id: str, text: str):
    """One customer message in one chat thread. Returns the agent's reply."""
    out = agent.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": thread_id}})
    return out["messages"][-1].content
