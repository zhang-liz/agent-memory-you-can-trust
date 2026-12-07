"""Helpers for webinar.ipynb. They keep each cell short and the output plain.

    from nb import *

The notebook goes in three parts: set up FalkorDB, connect the agent, use the memory.
The cells call the same functions as stage.py and the tests (steps/store.py, steps/memory.py,
steps/6_evals.py). Cells that call a model go through say(). With no model key (or NB_NO_MODEL=1), say() skips the
model: for chat 1 and chat 2 a scripted model makes the same tool calls, through the same tools,
the same checks and the same write path, so every later cell still has real state to read.
"""
import ast
import datetime as dt
import inspect
import logging
import os
import pathlib
import re
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "steps"))

import falkordb  # noqa: E402
import memory as M  # noqa: E402
from store import (ADMIN, CATALOG, HOST, PORT, READER, graph_name, load_catalog,  # noqa: E402
                   reset_customer, store_json)

ev = __import__("6_evals")
logging.getLogger("memory").addHandler(logging.NullHandler())  # the report prints the ALARM line; no red log text
logging.getLogger("memory").propagate = False

__all__ = ["falkordb", "M", "ev", "HOST", "PORT", "ADMIN", "READER", "CATALOG", "SCHEMA", "EMMA", "BOB",
           "CHAT1", "CHAT2", "SWAP", "OPEN_Q", "GIFTS_Q",
           "graph_name", "load_catalog", "reset_customer", "store_json",
           "fresh", "show", "out", "src", "login_rule", "tools", "say", "read_chat", "checks", "recover"]


def _lines():
    """The customers' messages, read from steps/agent_live.py (importing that file needs a model key)."""
    tree = ast.parse((ROOT / "steps" / "agent_live.py").read_text())
    return {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
            for t in n.targets if isinstance(t, ast.Name) and isinstance(n.value, (ast.Constant, ast.BinOp))
            and t.id.isupper() and _is_text(n.value)}


def _is_text(node):
    try:
        return isinstance(ast.literal_eval(node), str)
    except (ValueError, SyntaxError):
        return False


_L = _lines()
CHAT1, CHAT2, SWAP, OPEN_Q, GIFTS_Q = (_L[k] for k in ("CHAT1", "CHAT2", "SWAP", "OPEN_Q", "GIFTS_Q"))
EMMA, BOB = 1, 2
emma = M.write_graph(EMMA)
SCHEMA = M.ReadOnlyFalkorDBGraph.SCHEMA  # the data model, as text. The model reads the same text before it writes a query.


def no_model():
    """True when the model cells must not call a model: no key, no MODEL setting, or NB_NO_MODEL=1."""
    return os.getenv("NB_NO_MODEL") == "1" or not os.getenv("OPENAI_API_KEY") or not os.getenv("MODEL")


# ---------------------------------------------------------------- printing
EPOCH_MS = re.compile(r"\b1[5-9]\d{11}\b")  # a time in epoch ms, 2017 to 2033


def _date(ms):
    return dt.datetime.fromtimestamp(int(ms) / 1000).strftime("%b %d")


def _cell(v):
    """Dates print as dates, wherever they sit: a column, a list, or a whole edge the model returned."""
    return "" if v is None else EPOCH_MS.sub(lambda m: _date(m.group()), str(v))


def _table(rows):
    if not rows:
        print("   (no rows)")
        return
    cols = [c for c in rows[0] if c not in ("sku", "item_id", "id")]
    w = {c: max(len(c), *(len(_cell(r.get(c))) for r in rows)) for c in cols}
    print("   " + "  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("   " + "  ".join(_cell(r.get(c)).ljust(w[c]) for c in cols))


def _wrap(label, text):
    """One chat line, wrapped at word ends: Jupyter breaks long output lines in the middle of a word."""
    return textwrap.fill(text, 100, initial_indent=label.ljust(10), subsequent_indent=" " * 10)


def show(cypher, g=None):
    """Run one read-only query on Emma's graph (or g) and print the rows."""
    res = (g or emma).ro_query(textwrap.dedent(cypher).strip())
    _table([dict(zip([h[1] for h in res.header], r)) for r in res.result_set])
    print()


def out(text):
    """Print text so it reads well in a cell: long lines wrap at word ends, and a query written
    inside indented code loses that indent."""
    first, _, rest = str(text).strip().partition("\n")
    for line in [first] + textwrap.dedent(rest).splitlines():
        print(textwrap.fill(line, 100, subsequent_indent="    ") if line.strip() else "")


def src(what, start=None, n=None):
    """Show code from the repo: a function, or the lines of a file from the first line that holds
    `start` to the next blank line (or n lines)."""
    if start is None:
        text = inspect.getsource(what)
    else:
        lines = (ROOT / what).read_text().splitlines()
        i = next(k for k, line in enumerate(lines) if start in line)
        if i and lines[i - 1].lstrip().startswith("@"):
            i -= 1  # keep the decorator line
        j = i + n if n else next((k for k in range(i, len(lines)) if not lines[k].strip()), len(lines))
        text = "\n".join(lines[i:j])
    text = textwrap.dedent(text).rstrip()
    try:
        from IPython import get_ipython
        from IPython.display import Code, display
        if get_ipython() is not None:
            display(Code(text, language="python"))
            return
    except ImportError:
        pass
    print(text)


def login_rule(name):
    """One login's line from users.acl, with the password left out."""
    line = next(x for x in (ROOT / "users.acl").read_text().splitlines() if x.startswith(f"user {name} "))
    print(" ".join(f for f in line.split() if not f.startswith((">", "#"))))


def _report():
    """The facts this turn kept, one line each, with the customer's words."""
    for c, status, why in M.PROMOTE_LOG:
        if status in ("promoted", "noop"):
            quote = f'  "{c["quote"]}"' if status == "promoted" else ""
            print(f"   {why:<24} {c['kind']} {c['person']} {c['value']}{quote}")


def _fake_llm():
    from langchain_core.language_models import FakeListChatModel
    return FakeListChatModel(responses=["x"])


def tools(customer_id=EMMA):
    """The agent's memory tools for one customer, read from the real tool objects."""
    writes, reads = M.make_tools(customer_id, _fake_llm())
    for label, group in (("Write tools", writes), ("Read tools", reads)):
        print(label)
        for t in group:
            print(f"   {t.name}({', '.join(t.args)})")


# ---------------------------------------------------------------- state
def _saver(customer_id=EMMA):
    from langchain_falkordb.checkpoint import FalkorDBSaver
    return FalkorDBSaver(host=HOST, port=PORT, database=graph_name(customer_id), **ADMIN)


def _messages(customer_id, thread):
    tup = _saver(customer_id).get_tuple({"configurable": {"thread_id": thread}})
    return tup.checkpoint["channel_values"].get("messages", []) if tup else []


def fresh(customer_id=EMMA):
    """Start a customer from the seed: their orders and the memory from before the demo. No chats."""
    reset_customer(customer_id)
    print(f"{graph_name(customer_id)}: seed data only, no chats")


def read_chat(thread="chat-1"):
    """Read a stored chat back from Emma's graph, with a new saver. The chat lives in the graph."""
    msgs = [m for m in _messages(EMMA, thread) if m.type in ("human", "ai") and m.content]
    if not msgs:
        print(f"No stored chat {thread!r} yet. Run that chat's cell first.")
    for m in msgs:
        text = EPOCH_MS.sub(lambda x: _date(x.group()), M._text(m.content))
        who = "Emma:" if m.type == "human" else "Agent:"
        print("\n".join(_wrap(who if i == 0 else "", line) for i, line in enumerate(text.splitlines() or [""])))


# What the agent saves from chat 1 and chat 2, for runs with no model. The quotes are Emma's words.
SCRIPT = {
    "chat-1": (CHAT1, [("save_size", {"person": "me", "size": "M", "quote": "I wear a medium"}),
                       ("like_style", {"style": "outdoor", "quote": "I like outdoor stuff"}),
                       ("save_family", {"name": "Chloe", "role": "sister", "quote": "My sister Chloe"}),
                       ("save_size", {"person": "Chloe", "size": "S", "quote": "Chloe wears a small"}),
                       ("mark_gift", {"item": "denim jacket", "person": "Chloe",
                                      "quote": "The denim jacket in my last order was a gift for Chloe"})]),
    "chat-2": (CHAT2, [("save_size", {"person": "Chloe", "size": "M", "quote": "Chloe is a medium now"}),
                       ("forget_style", {"style": "outdoor", "quote": "forget that I like outdoor stuff"})]),
}


def _replay(thread):
    """One chat turn with a scripted model in place of the real one. The tools, the checks before a
    save, the stored chat and the write after the turn are the real ones."""
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage

    class Scripted(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self

    text, calls = SCRIPT[thread]
    turns = [AIMessage("", tool_calls=[{"name": name, "id": f"call-{i}", "args": args}])
             for i, (name, args) in enumerate(calls)] + [AIMessage("ok")]
    saver = _saver()
    writes, reads = M.make_tools(EMMA, _fake_llm())
    agent = create_agent(Scripted(messages=iter(turns)), tools=writes + reads, checkpointer=saver,
                         middleware=[M.promote_after_turn(EMMA, saver)])
    agent.invoke({"messages": [("user", text)]}, {"configurable": {"thread_id": thread}})


def recover(to="chat-2"):
    """If a model cell goes wrong on stage: put Emma's graph where it is after chat 1 ("chat-1") or
    after chat 2 ("chat-2"). No model: the scripted saves, the real write path, the real stored chat."""
    assert to in SCRIPT, f"recover('chat-1') or recover('chat-2'), not {to!r}"
    _clear()
    reset_customer(EMMA)
    _replay("chat-1")
    if to == "chat-2":
        _replay("chat-2")
    _clear()
    print(f"Emma's graph is as it is after {to}.")


def _clear():
    for log in (M.QUERY_LOG, M.ASK_LOG, M.PROMOTE_LOG, M.ALARM_LOG):
        log.clear()


# ---------------------------------------------------------------- the cells that call a model
def say(customer_id, thread, text):
    """One customer message in one chat. Prints the reply, the memory tools the agent used, each
    read with its rows, then the facts the write after the turn kept."""
    _clear()
    print(_wrap("Customer:", text))
    if no_model():
        if customer_id == EMMA and thread in SCRIPT and text == SCRIPT[thread][0]:
            _replay(thread)
            print(_wrap("Agent:", "(no model key: a scripted model made the saves below, through the same tools "
                                  "and the same write path)") + "\n")
        else:
            print(_wrap("Agent:", "(skipped: this cell needs a model key)"))
            return
    else:
        try:
            from agent import build_agent, chat
            reply = chat(build_agent(customer_id), thread, text)
        except (Exception, KeyboardInterrupt) as e:  # noqa: BLE001 - on stage: one plain line, no traceback
            fix = f' Then run recover("{thread}").' if customer_id == EMMA and thread in SCRIPT else ""
            print(f"\nThe model call did not finish ({type(e).__name__}). Show the saved run.{fix}")
            return
        reply = EPOCH_MS.sub(lambda m: _date(m.group()), M._text(reply))
        print("\n".join(_wrap("Agent:" if i == 0 else "", line) for i, line in enumerate(reply.splitlines() or [""])) + "\n")
    used = _tools_used(customer_id, thread)
    if used:
        print(_wrap("Tools:", ", ".join(used)) + "\n")
    for cypher, rows in M.QUERY_LOG:
        if cypher.startswith("// refused"):
            continue  # the model's query was sent back for one retry; the retry is the next entry
        print("   " + cypher.replace("\n", "\n   "))
        _table(rows)
        print()
    _report()


def _tools_used(customer_id, thread):
    """Names of the tools the agent called in the last turn of this chat, in order."""
    msgs = _messages(customer_id, thread)
    last = max((i for i, m in enumerate(msgs) if m.type == "human"), default=-1)
    return [c["name"] for m in msgs[last + 1:] if m.type == "ai" for c in (m.tool_calls or [])]


# ---------------------------------------------------------------- the cells with no model
def checks():
    """The four state checks from steps/6_evals.py: each one is a query that counts problems."""
    for name, result in ev.run_checks(emma, names=ev.STAGE).items():
        print(f"{result}  {name}")
