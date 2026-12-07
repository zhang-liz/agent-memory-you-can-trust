"""Run webinar.ipynb from top to bottom with no model, and check what each part prints.

    uv run --group notebook python tests/test_notebook.py

It never calls a model: it sets NB_NO_MODEL=1 for the kernel, even when .env has a key.
It reloads the catalog and resets Emma's and Bob's graphs (user_c1, user_c2).
"""
import ast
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
# The code is in the cells, as in the reference notebooks: no helper file, no printouts of repo files.
BANNED_IN_CELLS = ("bring_back_create_bug", "undo_create_bug", "missing_current(", ".door(", ".stage(",
                   "promote_now(", "behavior(", "src(", "import nb", "from nb", "recover(")
for c in nb.cells:
    if c.cell_type == "code":
        assert not [b for b in BANNED_IN_CELLS if b in c.source], c.source
    else:
        assert not re.search(r"^#.*\bfail", c.source, re.I | re.M), f"a heading names a failure:\n{c.source}"
heads = [line for c in nb.cells if c.cell_type == "markdown" for line in c.source.splitlines() if line.startswith("## ")]
assert heads[:3] == ["## 1. Set up FalkorDB", "## 2. Connect the agent", "## 3. Use the memory"], heads
assert not (ROOT / "nb.py").exists(), "the notebook has no helper file"
markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")

sys.path.insert(0, str(ROOT / "steps"))
import agent_live as live  # noqa: E402  (no model: NB_NO_MODEL is set above)
import store  # noqa: E402

ev = __import__("6_evals")


def squash(s):
    return " ".join(s.split())


def literal(snippet, name):
    """The value a code cell gives to `name` (a list or dict of plain text), read from the cell's source."""
    src = next(c.source for c in code if snippet in c.source)
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and n.targets[0].id == name)
    return ast.literal_eval(node.value)


def said(thread, agent="agent"):
    """The customer's message a chat cell sends, read from the cell's source."""
    src = next(c.source for c in code if f'shop_agent.chat({agent}, "{thread}"' in c.source)
    call = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "chat")
    return ast.literal_eval(call.args[2])


# 1. Set up FalkorDB: connect, a clean start, one graph per customer, the data, the data model, the read-only login
assert "docker compose up -d" in markdown
assert cell("db.connection.ping()").strip() == "True"
assert [squash(q) for q in literal("LOAD = [", "LOAD")] == [squash(q) for q in store.LOAD_CUSTOMER], \
    "the load queries typed in the notebook must be the ones in steps/store.py"
loaded = cell("for query in LOAD:")
assert "user_c1 loaded: Emma" in loaded and "user_c2 loaded: Bob" in loaded, loaded
assert "store_catalog loaded" in cell('catalog = db.select_graph("store_catalog")')
look = cell("RETURN o.id AS order, i.name AS item, i.size AS size")
assert "Denim Jacket" in look and re.search(r"product\s+category", look), look
model = cell("RETURN DISTINCT labels(a)[0], type(r), labels(b)[0]")
assert "(:Person)-[:PLACED]->(:Order)" in model and "(:Item)-[:FOR]->(:Person)" in model, model
assert "WEARS_SIZE {current, since, until, quote}" in markdown, "the data model picture"
import memory  # noqa: E402
picture = [x.split("  ")[0] for c in nb.cells if c.cell_type == "markdown" and "### The data model" in c.source
           for x in c.source.splitlines() if x.startswith("(:")]
assert len(picture) == 5 and all(x in memory.ReadOnlyFalkorDBGraph.SCHEMA for x in picture), \
    "the data model picture must be the text the model reads (memory.py SCHEMA)"
acl = next(x for x in (ROOT / "users.acl").read_text().splitlines() if x.startswith("user reader "))
rule = " ".join(f for f in acl.split() if not f.startswith((">", "#")))
assert rule in markdown and "+graph.ro_query" in rule and "-@all" in rule, rule
assert re.search(r"customer\s*\n\s*Emma\s*$", cell('username="reader"').strip(), re.M)

# 2. Connect the agent: one fact saved by hand through the real write path, the memory text, the prompt, the tools
assert cell("memory.save(emma").strip() == "promoted - add"
staged = cell("MATCH (c:Candidate {thread:'setup'})")
assert re.search(r"like\s+casual\s+I like casual stuff\s+promoted", staged), staged
assert re.search(r"casual\s+True\s+I like casual stuff\s+setup", staged), staged
texts = [out[i] for i, c in enumerate(code) if "memory.profile_text(emma_reader)" in c.source]
assert len(texts) == 2 and "Customer: Emma." in texts[0] and "Chloe" not in texts[0], texts
assert "Chloe (sister)" in texts[1] and "own size: M" in texts[1], texts
prompt = cell("print(shop_agent.PROMPT)")
assert prompt.startswith("You are the store's shopping assistant") and "Never guess a size." in prompt, prompt
listed = cell("shop_agent.memory_tools(customer_id=1)")
assert "save_size(person, size, quote)" in listed and "ask_memory(question)" in listed, listed
assert len(re.findall(r"^\w+\(", listed, re.M)) == 8, listed
seen = cell("for field, rule in tool.args.items():")
assert "size : ['XS', 'S', 'M', 'L', 'XL']" in seen and "one-off need" in seen, seen

# 3. Use the memory. The messages typed in the cells are the ones the live runs and the scripted model use
assert said("chat-1") == live.CHAT1 and said("chat-2") == live.CHAT2 and said("chat-3") == live.SWAP
assert said("chat-4") == live.OPEN_Q and said("chat-1", "bob_agent") == live.GIFTS_Q
tagged = [c for c in code if "model" in c.metadata.get("tags", [])]
assert len(tagged) == 5 and all("shop_agent.chat(" in c.source for c in tagged), "the five cells that call the model"
assert sum("shop_agent.chat(" in c.source for c in code) == 5

# chat 1: five facts through the real write path, each with its quote
assert "a scripted model made the saves" in cell('shop_agent.chat(agent, "chat-1"')
facts = cell("b.name AS to, r.quote AS quote, r.thread AS chat")
assert len(re.findall(r"^(Emma|Chloe|Denim Jacket)\s+(FAMILY|WEARS_SIZE|LIKES|FOR)\s", facts, re.M)) == 5, facts
assert facts.count("chat-1") == 5 and "Chloe wears a small" in facts and "formal" not in facts, facts

# chat 2: the old size keeps an end date; the dropped style too
assert "a scripted model made the saves" in cell('shop_agent.chat(agent, "chat-2"')
changed = cell("RETURN s.name AS likes, r.current AS current, r.until AS until_at")
assert re.search(r"S\s+False\s+[A-Z][a-z]{2} \d\d\s*\n\s*M\s+True", changed), changed
assert re.search(r"outdoor\s+False\s+[A-Z][a-z]{2} \d\d", changed) and re.search(r"casual\s+True", changed), changed

# Bob's graph has none of Emma's memories; the stored chat is read back; the four state checks pass
assert cell("show(bob, ").strip() == "(no rows)"
back = cell("shop_agent.chat_history(customer_id=1")
assert back.startswith("Customer:") and "I wear a medium" in back and "Agent:" in back, back
typed_checks = literal("CHECKS = {", "CHECKS")
assert {k: squash(v) for k, v in typed_checks.items()} == {k: squash(ev.CHECKS[k]) for k in ev.STAGE}, \
    "the checks typed in the notebook must be the four stage checks in steps/6_evals.py"
state = cell("CHECKS = {")
assert state.count("PASS  ") == 4 and "to fix" not in state, state
assert cell("db.close()").strip() == "Done.", "the closing cell"

# chat 3 with no model: the scripted model calls the real swap tool, so the next cell prints real reads
assert "a scripted model called the swap tool" in cell('shop_agent.chat(agent, "chat-3"')
read = cell("for query, rows in memory.reads():")
assert read.count("\nMATCH") + read.startswith("MATCH") == 2 and "WEARS_SIZE {current:true}" in read and "IN_STOCK" in read, read
assert re.search(r"Denim Jacket\s+S\s+Chloe\s+M\s+[A-Z][a-z]{2} \d\d", read), read  # the gift, Chloe's current size

# with no model, the other model cells say so and nothing else
for snippet in ('shop_agent.chat(agent, "chat-4"', 'shop_agent.chat(bob_agent, "chat-1"'):
    assert cell(snippet).strip() == "(skipped: this cell needs a model key)", cell(snippet)

# the optional last section: small, text only, three docs links; and no banned name anywhere
last = nb.cells[-1]
assert last.cell_type == "markdown" and last.source.startswith("## Optional: FalkorDB under other memory systems")
for name in ("graphiti", "mem0", "cognee"):
    assert f"https://docs.falkordb.com/agentic-memory/{name}" in last.source, name
assert len(last.source.splitlines()) <= 25, "the optional section stays small"
whole = "\n".join(c.source for c in nb.cells)
assert not re.search(r"\b(priya|maya|alice|acme|sarah chen)\b", whole + everything, re.I), "a banned name"

# no output line reports a failure. (Not covered here: on a real model error chat() returns one plain
# line, "The model call did not finish". That is a real event on stage, not a cell made to fail.)
SHOWS_FAILURE = r"\brejected\b|\brefused\b|\bFAIL\b|\bALARM\b|not saved:"
for must_fail in ("  rejected   family Chloe friend: the quote does not say 'friend'", "// refused: no current filter",
                  "FAIL  No duplicate current edges", "ALARM: 1 candidate", "not saved: 'L' is not"):
    assert re.search(SHOWS_FAILURE, must_fail), must_fail
ran = everything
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
