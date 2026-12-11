"""The store assistant in plain Python: a prompt, eight tools, and one loop. One graph per customer.

The tools stage facts. After each turn one step writes them (write_after_turn, in steps/memory.py).
The chat itself is stored in the same graph. The agent object keeps nothing between turns.

The notebook (webinar.ipynb) builds this same code in its cells; tests/test_notebook.py keeps the two the same.
With no model key (or NB_NO_MODEL=1) a scripted model stands in (steps/replay.py)."""
import inspect
import json
from dataclasses import dataclass

from falkordb import FalkorDB
from pydantic import ValidationError, create_model

import llm
from llm import model_client
from memory import (QUERY_LOG, RETURN_DAYS, Role, Size, Style, check_and_stage, clear_logs, do_ask_memory, find_items,
                    memory_note, profile_text, read_chat, save_message, write_after_turn, write_graph)
from store import ADMIN, DAY_MS, HOST, PORT, READER, now_ms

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
Reply in English, in one or two short plain sentences, with no list and no dashes.
For a one-off need: say you will keep it in mind for this chat only, and ask one short question that helps with it."""


@dataclass
class Turn:
    """What the app gives each tool. The model never sets these."""
    graph: object      # the customer's graph, with the app's login
    reader: object     # the same graph, with the read-only login
    chat_id: str
    message: str       # the customer's own words in this turn
    model: object      # the model client, for ask_memory
    find: object = None  # how the swap tool finds an item: the agent's own search (None: find_items)


# ---------------------------------------------------------------- the write tools: they only stage
def stage_checked(turn, kind, person, value, quote, new_name=None):
    """Check the fact against the customer's own words, then stage it. No fact is written here."""
    return check_and_stage(turn.graph, turn.message, kind, person, value, quote, turn.chat_id, new_name)


def save_size(turn, person: str, size: Size, quote: str) -> str:
    """Save the clothing size a person wears now. person is "me" for the customer, or a
    person's first name. Call it directly: people from earlier chats are already saved, and
    it says if the person is unknown. quote: the customer's exact words that state it."""
    return stage_checked(turn, "size", person, size, quote)


def save_family(turn, name: str, role: Role, quote: str) -> str:
    """Save a person in the customer's life: their first name and role. quote: the exact words.
    A size this person wears is a separate save_size call."""
    return stage_checked(turn, "family", name, role, quote, new_name=name)


def like_style(turn, style: Style, quote: str) -> str:
    """Save a style the customer likes in general. Standing preferences only: not a
    one-off need for a single event. quote: the exact words."""
    return stage_checked(turn, "like", "me", style, quote)


def forget_style(turn, style: Style, quote: str) -> str:
    """The customer no longer likes a style. The fact is ended and kept as history. quote: the exact words."""
    return stage_checked(turn, "forget", "me", style, quote)


def mark_gift(turn, item: str, person: str, quote: str) -> str:
    """The customer says an item they ordered was a gift for someone: save it. item: the
    item's name in their words, e.g. "denim jacket". person: a known person. quote: the exact words."""
    return stage_checked(turn, "gift", person, item, quote)


# ---------------------------------------------------------------- the read tools: the read-only login
def read_rows(graph, query, params=None):
    """Run a read-only query, one second at most. Keep it in the log that reads() returns."""
    result = graph.ro_query(query, params or {}, timeout=1000)
    rows = [dict(zip([column[1] for column in result.header], row)) for row in result.result_set]
    QUERY_LOG.append((query.strip(), rows))
    return rows


MY_ORDERS = """MATCH (:Person {me:true})-[:PLACED]->(o:Order)-[:CONTAINS]->(i:Item)
               RETURN i.name AS item, i.size AS size_bought, o.at AS ordered_at,
                      i.returned_at AS returned_at ORDER BY o.at DESC"""


def my_orders(turn) -> str:
    """The customer's orders: items, the size bought, order and return dates (epoch ms)."""
    return str(read_rows(turn.reader, MY_ORDERS))


GIFT_SIZE = """MATCH (o:Order)-[:CONTAINS]->(i:Item {id:$i})-[:FOR]->(p:Person)
               OPTIONAL MATCH (p)-[r:WEARS_SIZE {current:true}]->(z:Size)
               RETURN i.sku AS sku, i.name AS item, i.size AS bought, p.name AS gift_for,
                      z.name AS their_size, o.at AS ordered_at"""
STOCK_IN_SIZE = """MATCH (:Product {sku:$sku})-[s:IN_STOCK]->(:Size {name:$size})
                   RETURN s.qty AS in_stock"""


def swap_options(turn, item: str) -> str:
    """The customer wants to swap or exchange a gift they bought. item: its name in their words,
    e.g. "jacket". Returns who it was for, their size now, stock in that size, and the return window."""
    found = (turn.find or find_items)(turn.reader, item)        # the item she means, by name, even with a typo
    if not found:
        return f"no {item!r} in the orders; call my_orders to see them"
    rows = read_rows(turn.reader, GIFT_SIZE, {"i": found[0][0]})
    if not rows:
        return "no gift found for that item; ask who it was for"
    gift = rows[0]
    if gift["their_size"] is None:
        return f"{gift['item']} was a gift for {gift['gift_for']}, but their size is not known; ask for it"
    catalog_graph = FalkorDB(host=HOST, port=PORT, **READER).select_graph("store_catalog")   # the read-only login
    stock = read_rows(catalog_graph, STOCK_IN_SIZE, {"sku": gift["sku"], "size": gift["their_size"]})
    days = (now_ms() - gift["ordered_at"]) // DAY_MS
    return (f"{gift['item']} bought in {gift['bought']}, a gift for {gift['gift_for']}, who wears {gift['their_size']} now. "
            f"In stock in {gift['their_size']}: {stock[0]['in_stock'] if stock else 0}. "
            f"Ordered {days} days ago; returns and swaps are open for {RETURN_DAYS} days after the order: "
            + (f"{RETURN_DAYS - days} days left." if days <= RETURN_DAYS else "the window is closed."))


def ask_memory(turn, question: str) -> str:
    """Answer an open question about the customer's people, gifts, returns or sizes with a
    read-only query. Not for swaps or exchanges: use swap_options, which also checks stock
    and the return window. Returns the query and the rows it read."""
    return do_ask_memory(turn.model, turn.reader, question)


WRITE_TOOLS = [save_size, save_family, like_style, forget_style, mark_gift]
READ_TOOLS = [my_orders, swap_options, ask_memory]


# ---------------------------------------------------------------- what the model sees of a tool
def arguments(tool):
    """The arguments the model may pass: every one but the first (turn). The types are the rules."""
    fields = {name: (p.annotation, ...) for name, p in list(inspect.signature(tool).parameters.items())[1:]}
    return create_model(tool.__name__, **fields)


def spec(tool):
    """What the model reads about a tool: its name, its text, and the allowed values of each argument."""
    return {"type": "function", "function": {"name": tool.__name__, "description": inspect.getdoc(tool),
                                             "parameters": arguments(tool).model_json_schema()}}


def call_tool(tools, turn, name, json_args):
    """Run one tool call from the model. A value that is not allowed, or an error, goes back as text."""
    try:
        tool = next(t for t in tools if t.__name__ == name)
        return tool(turn, **arguments(tool)(**json.loads(json_args)).model_dump())
    except ValidationError as e:
        return f"not saved: {e.errors()[0]['loc'][0]}: {e.errors()[0]['msg']}"
    except Exception as e:  # noqa: BLE001 - a tool error must not stop the chat
        return f"query failed: {type(e).__name__}"


# ---------------------------------------------------------------- the agent: one loop
def run_turn(agent, chat_id, message):
    """One customer message. Yields each step as (name, data), so the caller can print it."""
    clear_logs()
    profile = profile_text(agent.reader)                           # 1. BEFORE the message: read memory
    yield "read memory", profile
    note = memory_note(agent.graph, chat_id)                       # facts not kept from the last turn, if any
    system = agent.prompt + "\n" + profile + (f"\nMemory note: {note}" if note else "")
    messages = [{"role": "system", "content": system}, *agent.history(agent.graph, chat_id),   # the chat so far
                {"role": "user", "content": message}]
    turn = Turn(agent.graph, agent.reader, chat_id, message, agent.model, agent.find)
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


# ---------------------------------------------------------------- for the scripts and the tests
def build_agent(customer_id: int, model=None):
    """model: leave it out. steps/replay.py and the tests pass a scripted model here."""
    return Agent(customer_id, model)


def chat(agent, thread_id: str, text: str):
    """One customer message in one chat. Returns the reply as text. The steps of the turn are kept in agent.steps."""
    agent.steps = list(agent.turn(thread_id, text))
    return next(data for step, data in agent.steps if step == "reply")


def chat_history(customer_id: int, thread_id: str):
    """A stored chat, read back from the customer's graph: [(who, text), ...]."""
    return [("Customer" if m["role"] == "user" else "Agent", m["content"])
            for m in read_chat(write_graph(customer_id), thread_id) if m["content"]]
