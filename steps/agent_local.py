"""The store assistant for a small local model: webinar-local.ipynb builds this same code in its cells.

The same agent as steps/agent.py (the same write tools, checks, loop and write after the turn), with one
change: the model writes no query. In place of ask_memory it gets fixed read tools. Each one runs a
query held in steps/memory.py (READ_FACTS, GIFTS) with the read-only login, and the model only fills the
values, picked from short lists (the JSON schema enums of each tool). Small models are weakest at
writing whole queries and good at picking from a list.

tests/test_notebook_local.py keeps the notebook and this file the same.
Run the stage beats with it: AGENT=local uv run python stage.py open"""
from dataclasses import dataclass

from falkordb import FalkorDB

import llm
from agent import (WRITE_TOOLS, call_tool, chat, chat_history, forget_style, like_style, mark_gift,  # noqa: F401
                   my_orders, save_family, save_size, spec, swap_options)
from llm import model_client
from memory import (READ_FACTS, Fact, Gifts, When, clear_logs, do_my_gifts, facts_text, find_items, fixed_read,
                    memory_note, profile_text, read_chat, save_message, who, write_after_turn)
from store import ADMIN, HOST, PORT, READER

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
- gifts they bought, returned gifts, and the size now of the person a gift was for: my_gifts
- sizes, styles or family, now or before: read_facts. person: the name or role they asked about, as
  they said it ("Jessica", "sister"), "me" for the customer, or "everyone" only for all their people.
  when: "history" if they ask about before or a change, else "now"
If a read finds nothing, say "I don't know" in those words. Never guess a size.
Reply in English, in one or two short plain sentences, with no list and no dashes.
For a one-off need: say you will keep it in mind for this chat only, and ask one short question that helps with it."""


@dataclass
class Turn:
    """What the app gives each tool. The model never sets these."""
    graph: object      # the customer's graph, with the app's login
    reader: object     # the same graph, with the read-only login
    chat_id: str
    message: str       # the customer's own words in this turn
    find: object = None  # how the swap tool finds an item: the agent's own search (None: find_items)


# ---------------------------------------------------------------- the fixed read tools: the read-only login
def my_gifts(turn, which: Gifts) -> str:
    """The gifts the customer bought: the item, who it was for, returned or not, and that person's
    size now. which: "returned", "not returned", or "all"."""
    return do_my_gifts(turn.reader, which)


def read_facts(turn, person: str, fact: Fact, when: When) -> str:
    """Read saved facts. person: the name or role the customer asked about, as they said it ("Jessica",
    "sister"), even if it is not a known person; "me" for the customer; "everyone" only for all their people.
    fact: size, style (the customer's own) or family. when: "now" for the facts true now,
    "history" for the ended ones too, with dates. Says so when nothing is saved."""
    rows = fixed_read(turn.reader, READ_FACTS[fact], {"person": who(person), "when": when})
    return facts_text(person, fact, when, rows)


READ_TOOLS = [my_orders, swap_options, my_gifts, read_facts]


# ---------------------------------------------------------------- the agent: one loop (as in agent.py)
def run_turn(agent, chat_id, message):
    """One customer message. Yields each step as (name, data), so the caller can print it."""
    clear_logs()
    profile = profile_text(agent.reader)                           # 1. BEFORE the message: read memory
    yield "read memory", profile
    note = memory_note(agent.graph, chat_id)                       # facts not kept from the last turn, if any
    system = agent.prompt + "\n" + profile + (f"\nMemory note: {note}" if note else "")
    messages = [{"role": "system", "content": system}, *agent.history(agent.graph, chat_id),   # the chat so far
                {"role": "user", "content": message}]
    turn = Turn(agent.graph, agent.reader, chat_id, message, agent.find)
    for _ in range(25):                                            # 2. the model works, one tool call at a time
        reply = agent.model.chat.completions.create(
            model=llm.NAME, messages=messages, tools=[spec(tool) for tool in agent.tools],
            parallel_tool_calls=False, temperature=0).choices[0].message
        messages.append(reply)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            yield "tool call", (call.function.name, call.function.arguments)
            result = call_tool(agent.tools, turn, call.function.name, call.function.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            yield "tool result", result
    save_message(agent.graph, chat_id, "user", message)            # saved with the reply: a failed turn saves nothing
    save_message(agent.graph, chat_id, "assistant", reply.content or "")
    yield "reply", reply.content or ""
    yield "write memory", write_after_turn(agent.graph, chat_id)   # 3. AFTER the turn: write the staged facts


class Agent:
    """The assistant for one customer. The login gives the customer id. The model never sees it."""

    def __init__(self, customer_id, model=None, tools=None, prompt=None):
        name = f"user_c{int(customer_id)}"                                         # the customer's graph
        self.graph = FalkorDB(host=HOST, port=PORT, **ADMIN).select_graph(name)      # the app's login
        self.reader = FalkorDB(host=HOST, port=PORT, **READER).select_graph(name)    # the same graph, read-only login
        self.model = model or model_client()
        self.tools = tools or WRITE_TOOLS + READ_TOOLS
        self.prompt = prompt or PROMPT                                             # the rules: PROMPT, or a newer version
        self.find = find_items          # how it finds an item she names; the agent can learn a better search
        self.history = read_chat        # how it reads the chat so far; the agent can learn a shorter way

    def turn(self, chat_id, message):
        return run_turn(self, chat_id, message)


def build_agent(customer_id: int, model=None):
    """model: leave it out. steps/replay.py and the tests pass a scripted model here."""
    return Agent(customer_id, model)
