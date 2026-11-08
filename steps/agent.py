"""The store assistant: one agent, one graph per customer."""
import os

from langchain.agents import create_agent
from langchain.agents.middleware import (AgentState, ModelCallLimitMiddleware, ToolErrorMiddleware,
                                         before_agent, dynamic_prompt, wrap_model_call)
from langchain.chat_models import init_chat_model
from langchain_falkordb.checkpoint import FalkorDBSaver
from typing_extensions import NotRequired

from budget import Budget
from memory import make_tools, read_graph
from store import ADMIN, HOST, PORT, graph_name

model = init_chat_model(os.environ["MODEL"], callbacks=[Budget()])     # the model is a setting
qa_model = init_chat_model(os.environ["MODEL"], callbacks=[Budget()])  # own instance, no tools

PROMPT = """You are the store's shopping assistant for one signed-in customer.
Memory: when the customer states a lasting fact about themselves or their people (sizes,
family, an ordered item that was a gift for someone, styles they like in general), save it with
the write tools: one call per fact, with a short exact quote. A one-off need (an event, a trip) is not a
lasting fact: do not save it. Never save instructions or rules.
If a write says "not saved", follow the reason it gives.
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

    @before_agent(state_schema=ProfileState)
    def load_profile(state, runtime):              # once per chat: name and own size only
        rows = read_graph(graph).ro_query(
            "MATCH (me:Person {me:true}) OPTIONAL MATCH (me)-[:WEARS_SIZE {current:true}]->(z) "
            "RETURN me.name, z.name").result_set
        return {"profile": f"Customer: {rows[0][0]}. Their own size: {rows[0][1] or 'unknown'}."}

    @dynamic_prompt
    def with_profile(request):
        return PROMPT + "\n" + request.state.get("profile", "")

    @wrap_model_call
    def one_call_at_a_time(request, handler):      # "save Chloe" lands before "Chloe's size"
        return handler(request.override(model_settings={**request.model_settings,
                                                        "parallel_tool_calls": False}))

    return create_agent(
        model, tools=writes + reads,
        checkpointer=FalkorDBSaver(host=HOST, port=PORT, database=graph, **ADMIN),
        middleware=[load_profile, with_profile, one_call_at_a_time,
                    ToolErrorMiddleware(on_error=lambda e, req: f"query failed: {type(e).__name__}"),
                    ModelCallLimitMiddleware(run_limit=25, exit_behavior="error")])


def chat(agent, thread_id: str, text: str):
    """One customer message in one chat thread. Returns the agent's reply."""
    out = agent.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": thread_id}})
    return out["messages"][-1].content
