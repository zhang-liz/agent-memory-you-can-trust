"""The store assistant: one agent, one graph per customer. The tools stage facts; after each turn
one promote step writes them (memory.promote_after_turn).

The model is created on first use, so importing this file needs no model key. With no key (or
NB_NO_MODEL=1) a scripted model stands in (steps/replay.py): for chat 1 and chat 2 it makes the same
saves through the same agent, the same tools and the same write path."""
import datetime as dt
import logging
import os
import re
import sys
import textwrap

from langchain.agents import create_agent
from langchain.agents.middleware import (AgentState, ModelCallLimitMiddleware, ToolErrorMiddleware,
                                         before_agent, dynamic_prompt, wrap_model_call)
from langchain.chat_models import init_chat_model
from langchain_falkordb.checkpoint import FalkorDBSaver
from typing_extensions import NotRequired

from budget import Budget
from memory import (ALARM_LOG, ASK_LOG, PROMOTE_LOG, QUERY_LOG, _text, make_tools, profile_text,
                    promote_after_turn, read_graph)
from store import ADMIN, HOST, PORT, graph_name

_MODELS = {}


def _model(name):
    """"model" for the agent, "qa_model" for ask_memory (its own instance, no tools). The model is a setting."""
    if name not in _MODELS:
        if no_model():
            from langchain_core.language_models import FakeListChatModel
            from replay import scripted_model
            _MODELS[name] = scripted_model() if name == "model" else FakeListChatModel(responses=["x"])
        else:
            _MODELS[name] = init_chat_model(os.environ["MODEL"], callbacks=[Budget()])
    return _MODELS[name]


def __getattr__(name):  # agent.model and agent.qa_model still work, created on first use
    if name in ("model", "qa_model"):
        return _model(name)
    raise AttributeError(name)


def no_model():
    """True when no model can be called: no key, no MODEL setting, or NB_NO_MODEL=1 (the tests)."""
    return os.getenv("NB_NO_MODEL") == "1" or not os.getenv("OPENAI_API_KEY") or not os.getenv("MODEL")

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
If a read finds nothing, say you don't know. Never guess a size.
Reply in one or two short plain sentences, with no list. For a one-off need: say you will keep it in
mind for this chat only, and ask one short question that helps with it."""


class ProfileState(AgentState):
    profile: NotRequired[str]


def build_agent(customer_id: int, model=None):
    """The login gives the customer id. The app turns it into one graph name.
    model: leave it out. steps/replay.py passes its scripted model here."""
    graph = graph_name(customer_id)               # user_c<id>: the model never sees it
    writes, reads = make_tools(customer_id, _model("qa_model"))

    saver = FalkorDBSaver(host=HOST, port=PORT, database=graph, **ADMIN)  # the chat lives in the same graph

    @before_agent(state_schema=ProfileState)
    def load_profile(state, runtime):  # before every message (each invoke), not once per chat
        for log in (QUERY_LOG, ASK_LOG, PROMOTE_LOG, ALARM_LOG):  # the read and write logs start empty for each message
            log.clear()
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
        model or _model("model"), tools=writes + reads,
        checkpointer=saver,
        middleware=[load_profile, with_profile, one_call_at_a_time,
                    ToolErrorMiddleware(on_error=lambda e, req: f"query failed: {type(e).__name__}"),
                    ModelCallLimitMiddleware(run_limit=25, exit_behavior="error"),
                    promote_after_turn(customer_id, saver)])  # the one writer of facts, after each turn


IN_NOTEBOOK = "ipykernel" in sys.modules
if IN_NOTEBOOK:  # an alarm from the write after a turn is kept in memory.ALARM_LOG; no red log text on a shared screen
    logging.getLogger("memory").addHandler(logging.NullHandler())
    logging.getLogger("memory").propagate = False


def _for_screen(text):
    """In a notebook: wrap long lines at word ends (Jupyter breaks them inside a word) and print times as dates."""
    if not IN_NOTEBOOK:
        return text
    text = re.sub(r"\b1[5-9]\d{11}\b", lambda m: dt.datetime.fromtimestamp(int(m.group()) / 1000).strftime("%b %d"), text)
    return "\n".join(textwrap.fill(line, 100) if line.strip() else "" for line in text.splitlines())


def chat(agent, thread_id: str, text: str):
    """One customer message in one chat thread. Returns the agent's reply as text.
    The read and write logs in memory.py start empty for each message. If the model call does not
    finish inside a notebook, the reply is one plain line (no traceback on a shared screen)."""
    for log in (QUERY_LOG, ASK_LOG, PROMOTE_LOG, ALARM_LOG):
        log.clear()
    try:
        out = agent.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": thread_id}})
    except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001
        if not IN_NOTEBOOK:  # scripts and tests get the real error
            raise
        return f"The model call did not finish ({type(e).__name__}). Show the saved run."
    return _for_screen(_text(out["messages"][-1].content))


def memory_tools(customer_id: int):
    """The agent's memory tools for one customer: (write tools, read tools). Needs no model key."""
    from langchain_core.language_models import FakeListChatModel
    return make_tools(customer_id, FakeListChatModel(responses=["x"]))


def chat_history(customer_id: int, thread_id: str):
    """A stored chat, read back from the customer's graph with a new saver: [(who, text), ...]."""
    saver = FalkorDBSaver(host=HOST, port=PORT, database=graph_name(customer_id), **ADMIN)
    tup = saver.get_tuple({"configurable": {"thread_id": thread_id}})
    msgs = tup.checkpoint["channel_values"].get("messages", []) if tup else []
    return [("Customer" if m.type == "human" else "Agent", _for_screen(_text(m.content)))
            for m in msgs if m.type in ("human", "ai") and m.content]
