"""Run webinar.ipynb from top to bottom with no model, and check what each part prints.

    uv run --group notebook python tests/test_notebook.py

It never calls a model: it sets NB_NO_MODEL=1 for the kernel, even when .env has a key.
It reloads the catalog and resets Emma's and Bob's graphs (user_c1, user_c2).
"""
import os
import pathlib
import re
import sys

import nbformat
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["NB_NO_MODEL"] = "1"  # the kernel gets this environment
os.chdir(ROOT)

nb = nbformat.read(ROOT / "webinar.ipynb", as_version=4)
assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code"), "commit the notebook with its outputs cleared"
NotebookClient(nb, timeout=120, kernel_name="python3").execute()


def text(cell):
    parts = []
    for o in cell.get("outputs", []):
        if o.output_type == "stream":
            assert o.name == "stdout", f"a cell wrote to stderr:\n{o.text[:400]}"
            parts.append(o.text)
        elif o.output_type in ("display_data", "execute_result"):
            parts.append(o.data.get("text/plain", ""))
        else:
            raise AssertionError(f"a cell raised an error: {o.get('ename')}: {o.get('evalue')}")
    return "".join(parts)


code = [c for c in nb.cells if c.cell_type == "code"]
out = {i: text(c) for i, c in enumerate(code)}


def cell(snippet):
    """The output of the one code cell whose source holds this snippet."""
    hits = [i for i, c in enumerate(code) if snippet in c.source]
    assert len(hits) == 1, (snippet, hits)
    return out[hits[0]]


everything = "\n".join(out.values())

# The notebook shows how to build it the right way, step by step. No cell shows a failure on purpose.
BANNED_IN_CELLS = ("bring_back_create_bug", "undo_create_bug", "missing_current(", "M.door(", "M.stage(",
                   "promote_now(", "behavior(")
for c in nb.cells:
    if c.cell_type == "code":
        assert not [b for b in BANNED_IN_CELLS if b in c.source], c.source
    else:
        assert not re.search(r"^#.*\bfail", c.source, re.I | re.M), f"a heading names a failure:\n{c.source}"
heads = [line for c in nb.cells if c.cell_type == "markdown" for line in c.source.splitlines() if line.startswith("## ")]
assert heads[:3] == ["## 1. Set up FalkorDB", "## 2. Connect the agent", "## 3. Use the memory"], heads

# 1. Set up FalkorDB: start, connect, one graph per customer, the data model, the data, the read-only login
compose = cell('src("docker-compose.yml"')
assert "image: falkordb/falkordb" in compose and "users.acl" in compose, compose
assert cell("db.connection.ping()").strip() == "True"
graph = cell("emma = db.select_graph(graph_name(EMMA))")
assert "def graph_name(" in graph and graph.strip().endswith("'user_c1'"), graph
model = cell("print(SCHEMA)")
assert "WEARS_SIZE {current, since, until, quote}" in model and "current = true means" in model, model
assert "UNWIND $ps AS p" in cell('src("steps/store.py", "def load_catalog")')
loaded = cell("reset_customer(EMMA, db)")
assert all(g in loaded for g in ("'store_catalog'", "'user_c1'", "'user_c2'")), loaded
look = cell("RETURN o.id AS order, i.name AS item, i.size AS size")
assert "Denim Jacket" in look and re.search(r"product\s+category", look), look
rule = cell('login_rule("reader")')
assert rule.startswith("user reader on") and "+graph.ro_query" in rule and "-@all" in rule and ">" not in rule, rule
assert re.search(r"customer\s*\n\s+Emma\s*$", rule.strip(), re.M), rule

# 2. Connect the agent: the code views show the real code; the tool list comes from the real tools
views = cell('src("steps/memory.py", "def save_size")')
assert 'Size = Literal["XS", "S", "M", "L", "XL"]' in views and "def save_size(" in views and "def like_style(" in views
assert "one-off need" in views, "the like_style docstring is the point of this view"
assert "def check_write(" in cell("src(M.check_write)")
assert "def do_ask_memory(" in cell("src(M.do_ask_memory)")
listed = cell("tools()")
assert "save_size(person, size, quote)" in listed and "ask_memory(question)" in listed, listed
assert len(re.findall(r"^   \w+\(", listed, re.M)) == 8, listed
login = cell('src("steps/agent.py", "def build_agent", n=28)')
assert "def build_agent(customer_id: int):" in login and "graph_name(customer_id)" in login, login
assert "profile_text(read_graph(graph))" in login and "promote_after_turn(customer_id, saver)" in login, login
prompt = cell("""src("steps/agent.py", 'PROMPT = \"\"\"')""")
assert prompt.strip().startswith("PROMPT = ") and "Never guess a size." in prompt, prompt
bob_alone = cell("db.select_graph(graph_name(BOB))")
assert bob_alone.strip() == "(no rows)", bob_alone
assert cell("db.close()").strip() == "Done.", "the closing cell"
assert "database=graph" in login and "import" not in login, "the view ends on the chat saver line"

# 3. Use the memory. Chat 1: five facts through the real write path, each with its quote
sys.path.insert(0, str(ROOT))
import nb as helpers  # noqa: E402  (no model: NB_NO_MODEL is set above)
assert any(f"> {helpers.CHAT1}" in c.source for c in nb.cells if c.cell_type == "markdown"), \
    "the notebook quotes Emma's chat 1 message; it must match CHAT1 in steps/agent_live.py"
chat1 = cell('say(EMMA, "chat-1", CHAT1)')
assert "Tools:    save_size, like_style, save_family, save_size, mark_gift" in chat1, chat1
assert len(re.findall(r'^   add .*".+"$', chat1, re.M)) == 5, chat1
facts = cell("r.quote AS quote, r.thread AS chat")
assert len(re.findall(r"^\s+(Emma|Chloe|Denim Jacket)\s+(FAMILY|WEARS_SIZE|LIKES|FOR)\s", facts, re.M)) == 5, facts
assert facts.count("chat-1") == 5 and "Chloe wears a small" in facts and "formal" not in facts, facts

# chat 2: the old size keeps an end date
chat2 = cell('say(EMMA, "chat-2", CHAT2)')
assert "update (ended S)" in chat2 and "ended (kept as history)" in chat2, chat2
assert "Tools:    save_size, forget_style" in chat2, chat2
sizes = cell("r.until AS until_at ORDER BY r.since\"\"\")")
assert re.search(r"S\s+False\s+[A-Z][a-z]{2} \d\d\s*\n\s+M\s+True", sizes), sizes

# the stored chat is read back from the graph; the four state checks pass
back = cell('read_chat("chat-1")')
assert back.startswith("Emma:") and "I wear a medium" in back and "Agent:" in back, back
state = cell("checks()")
assert "MATCH" in state and state.count("PASS  ") == 4, state

# recovery puts Emma's graph back with no model
assert "as it is after chat-1" in cell('recover("chat-1")') and "as it is after chat-2" in cell('recover("chat-2")')

# with no model, the other model cells say so and nothing else
for snippet in ('say(EMMA, "chat-3", SWAP)', 'say(EMMA, "chat-5", OPEN_Q)', 'say(BOB, "chat-1", GIFTS_Q)'):
    assert "skipped: this cell needs a model key" in cell(snippet), snippet

# no output line reports a failure. (Not covered here: on a real model error say() prints one plain
# line, "The model call did not finish". That is a real event on stage, not a cell made to fail.)
SHOWS_FAILURE = r"\brejected\b|\brefused\b|\bFAIL\b|\bALARM\b|not saved:"
for must_fail in ("  rejected   family Chloe friend: the quote does not say 'friend'", "// refused: no current filter",
                  "FAIL  No duplicate current edges", "ALARM: 1 candidate", "not saved: 'L' is not"):
    assert re.search(SHOWS_FAILURE, must_fail), must_fail
ran = "\n".join(out[i] for i, c in enumerate(code) if not c.source.startswith("src("))  # code views are not runs
assert not re.findall(SHOWS_FAILURE, ran), re.findall(SHOWS_FAILURE, ran)

# nothing on screen that the webinar keeps off screen
# (the word "Call" alone is fine: the save tool's own docstring says "Call it directly")
OFF_SCREEN = (r"\b\d+(?:\.\d+)?[ ]?(?-i:ms|s|sec|secs|seconds?)\b|latency|\b\d[\d,.]*\s+(?:\w+[ _])?(?:tokens?|calls?)\b"
              r"|\$\d|\bUSD\b|langchain|langsmith|langgraph|Traceback")
for must_fail in ("took 2.1 s", "3 seconds", "12 ms", "0.05 USD", "$0.05", "1200 input_tokens", "5 model calls", "LangGraph"):
    assert re.search(OFF_SCREEN, must_fail, re.I), must_fail
for must_pass in ("Call it directly", "WEARS_SIZE  S", "S     False    Dec 06", "add   size me M", "chat-1"):
    assert not re.search(OFF_SCREEN, must_pass, re.I), must_pass
bad = re.findall(OFF_SCREEN, everything, re.I)
assert not bad, bad
# the cells themselves are on screen too: the same rules for every markdown and code cell
typed = "\n".join(c.source for c in nb.cells)
bad = re.findall(OFF_SCREEN, typed, re.I)
assert not bad, bad
assert not re.search(r"\b1[5-9]\d{11}\b", everything), "a raw epoch time is on screen"
print(f"OK: {len(code)} code cells ran with no model; the output is as the webinar shows it")
