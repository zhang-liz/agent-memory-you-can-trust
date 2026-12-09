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
sys.path.insert(0, str(ROOT / "steps"))
sys.path.insert(0, str(ROOT / "tests"))
import notebook_checks  # noqa: E402
import store  # noqa: E402

GRAPHS_BEFORE = store.admin_db().list_graphs()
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
# parts 4-7 are the lessons: they reuse names from parts 1-3, so the one-cell checks look at parts 1-3 only
PART4 = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## 4."))
core = [c for c in nb.cells[:PART4] if c.cell_type == "code"]
out = {i: text(c) for i, c in enumerate(code)}


def cell(snippet):
    """The output of the one code cell whose source holds this snippet."""
    hits = [i for i, c in enumerate(code) if snippet in c.source]
    assert len(hits) == 1, (snippet, hits)
    return out[hits[0]]


everything = "\n".join(out.values())


def squash(s):
    return " ".join(s.split())

# The notebook shows how to build it the right way, step by step. No cell shows a failure on purpose.
# The code is in the cells, as in the reference notebooks: the queries, the tools, the agent loop, and the code
# that prints the rows and the steps of a chat (Liz, 2026-12-09: "show as much as possible to the user how to
# actually do it"). Only the picture (draw) is in steps/show.py. No printouts of repo files.
BANNED_IN_CELLS = ("bring_back_create_bug", "undo_create_bug", ".stage(",
                   "promote_now(", "behavior(", "src(", "import nb", "from nb", "recover(")
for c in nb.cells:
    if c.cell_type == "code":
        assert not [b for b in BANNED_IN_CELLS if b in c.source], c.source
    else:
        assert not re.search(r"^#.*\bfail", c.source, re.I | re.M), f"a heading names a failure:\n{c.source}"
heads = [line for c in nb.cells if c.cell_type == "markdown" for line in c.source.splitlines() if line.startswith("## ") and not line.startswith("## Contents")]
heads = [re.sub(r'\s*<a id="[^"]*"></a>$', "", h) for h in heads]
assert heads[:3] == ["## 1. Set up FalkorDB", "## 2. Build the agent", "## 3. Use the memory"], heads
assert not (ROOT / "nb.py").exists(), "the notebook has no helper file"
markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")

import agent_live as live  # noqa: E402  (no model: NB_NO_MODEL is set above)

ev = __import__("6_evals")


def literal(snippet, name):
    """The value a code cell gives to `name` (a list or dict of plain text), read from the cell's source."""
    src = next(c.source for c in code if snippet in c.source)
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and n.targets[0].id == name)
    return ast.literal_eval(node.value)


def said(thread, agent="agent"):
    """The customer's message a chat cell sends, read from the cell's source."""
    src = next(c.source for c in code if f'chat({agent}, "{thread}"' in c.source)
    call = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "chat")
    return ast.literal_eval(call.args[2])


# 1. Set up FalkorDB: connect, a clean start, one graph per customer, the data, the data model, the read-only login
assert "docker compose up -d" in markdown
assert cell("db.connection.ping()").strip() == "True"
typed = literal("LOAD_PEOPLE = [", "LOAD_PEOPLE") + literal("LOAD_ORDERS = [", "LOAD_ORDERS")
assert "LOAD = LOAD_PEOPLE + LOAD_ORDERS" in "\n".join(c.source for c in code)
assert [squash(q) for q in typed] == [squash(q) for q in store.LOAD_CUSTOMER], \
    "the load queries typed in the notebook must be the ones in steps/store.py"
loaded = cell("for query in LOAD:")
assert "user_c1 loaded: Emma" in loaded and "user_c2 loaded: Bob" in loaded, loaded
assert "store_catalog loaded" in cell('catalog = db.select_graph("store_catalog")')
look = cell("RETURN o.id AS order, i.name AS item, i.size AS size")
assert "Denim Jacket" in look and re.search(r"product\s+category", look), look
model = cell("ORDER BY source, edge, target")
assert "(:Person)-[:PLACED]->(:Order)" in model and "(:Item)-[:FOR]->(:Person)" in model, model
assert "WEARS_SIZE {current, since, until, quote}" in markdown, "the data model picture"
import memory  # noqa: E402
picture = [x.split("  ")[0] for c in nb.cells if c.cell_type == "markdown" and "### The data model" in c.source
           for x in c.source.splitlines() if x.startswith("(:")]
assert len(picture) == 5 and all(x in memory.SCHEMA for x in picture), \
    "the data model picture must be the text the model reads (memory.py SCHEMA)"
acl = next(x for x in (ROOT / "users.acl").read_text().splitlines() if x.startswith("user reader "))
rule = " ".join(f for f in acl.split() if not f.startswith((">", "#")))
assert rule in markdown and "+graph.ro_query" in rule and "-@all" in rule, rule
assert re.search(r"customer\s*\n\s*Emma\s*$", cell('"username": "reader"').strip(), re.M)

# 2. Build the agent: one fact saved by hand through the real write path, the memory text, the prompt, the tools, the loop
assert cell("emma.query(WRITE_LIKE").strip() == "promoted"
staged = cell("MATCH (c:Candidate {thread:'setup'})")
assert re.search(r"like\s+casual\s+I like casual stuff\s+promoted", staged), staged
assert re.search(r"casual\s+True\s+I like casual stuff\s+setup", staged), staged
texts = [out[i] for i, c in enumerate(code) if c in core and "profile_text(emma_reader)" in c.source]
assert len(texts) == 1 and "Customer: Emma." in texts[0] and "Chloe" not in texts[0], texts
listed = cell("for tool in WRITE_TOOLS + READ_TOOLS:")
assert "save_size(person, size, quote)" in listed and "ask_memory(question)" in listed, listed
assert len(re.findall(r"^\w+\(", listed, re.M)) == 8, listed
seen = cell("for field, rule in spec(tool)")
assert "size : ['XS', 'S', 'M', 'L', 'XL']" in seen and "one-off need" in seen, seen

# 3. Use the memory. The messages typed in the cells are the ones the live runs and the scripted model use
assert said("chat-1") == live.CHAT1 and said("chat-2") == live.CHAT2 and said("chat-3") == live.SWAP
tagged = [c for c in code if "model" in c.metadata.get("tags", [])]
assert len(tagged) == 3 and all(re.search(r"^chat\(", c.source, re.M) for c in tagged), "the three cells that call the model"
assert sum(bool(re.search(r"^chat\(", c.source, re.M)) for c in code) == 3

# the agent is built in the cells: the prompt, the chat storage, the tools, what the model sees, the loop, the agent.
# Each line of those cells is a line of steps/agent.py or steps/memory.py, so the notebook and the repo cannot drift.
repo_lines = {line.strip() for f in ("agent.py", "memory.py") for line in (ROOT / "steps" / f).read_text().splitlines()}
NOTEBOOK_ONLY = ("for tool in WRITE_TOOLS + READ_TOOLS:", 'print(f"{tool.__name__}(', "agent = Agent(customer_id=1)",
                 "print(textwrap.fill(profile_text(emma_reader), 100))")
for marker in ('PROMPT = """', 'SAVE_MESSAGE = """', "class Turn:", "def save_size(", "def profile_text(", "def my_orders(",
               "def swap_options(", "def ask_memory(", "def arguments(tool):", "def run_turn(agent, chat_id, message):", "class Agent:"):
    built = [c.source for c in code if marker in c.source]
    assert len(built) == 1, f"one cell builds {marker!r}"
    for line in built[0].splitlines():
        assert line.strip() in repo_lines or line.strip().startswith(NOTEBOOK_ONLY), f"not in the repo: {line!r}"
# the agent runs the code in the cells: each step it calls is defined in a cell, as the same text as in the repo
# (steps/memory.py keeps its copy for stage.py, the scripts and the tests). Liz, 2026-12-09: "there are some
# functions that you still like some process steps you hide everything under the helper function."
notebook_checks.check_same_text(nb, ROOT / "steps")
notebook_checks.check_repo_calls(nb)
loop = next(c.source for c in code if "def run_turn(" in c.source)
for step in ("# 1. BEFORE the message: read memory", "# 2. the model works, one tool call at a time",
             "# 3. AFTER the turn: write the staged facts"):
    assert step in loop, step

# each chat prints its steps in order: the read before the message, the tool calls, the reply, the write after
turn1 = cell('chat(agent, "chat-1"')
order = ["BEFORE THE MESSAGE: read memory", "CUSTOMER", "AGENT calls the tool save_size", "TOOL result",
         "AGENT replies", "AFTER THE TURN: write memory"]
assert [turn1.index(x) for x in order] == sorted(turn1.index(x) for x in order), turn1
assert turn1.count("AGENT calls the tool ") == 5 and turn1.count("staged: ") == 5, turn1
assert "quote = 'I wear a medium'" in turn1 and "Noah (friend)" in squash(turn1.split("CUSTOMER")[0]), turn1

# the two queries of a write are in the cells, and they are the queries the repo runs
flat = lambda q: " ".join(q.split())
by_hand = "\n".join(c.source for c in code)
assert all(f"WRITE_{kind.upper()} = " in by_hand for kind in memory.WRITE), "each write query is a cell (same text: above)"
assert flat(memory.STAGE) in flat(by_hand), "the stage query"
assert "print(WRITE_SIZE)" in by_hand, "the size update query shown after chat 2"
# the pictures, the jump bar under each part's heading, the recaps and the links back to the contents
notebook_checks.check_navigation(nb, ROOT)
assert "Messages in chat 3 before this one: 0" in cell('chat(agent, "chat-3"'), "chat 3 starts empty"

import show  # noqa: E402  (display code only)
assert flat(show.MEMORY_EDGES) in flat(markdown), "the query behind the picture is shown"
assert not [c for c in code if "def draw(" in c.source], "the picture code is in steps/show.py"
for name in ("def print_rows(", "def print_table(", "def chat("):
    assert len([c for c in code if name in c.source]) == 1, f"one cell defines {name}"
assert not [c for c in code if re.search(r"(?<![\w.])(show|table)\(", c.source)], "every query and its rows are printed in the cell"
assert not [c for c in code if re.search(r"memory\.(read_graph|write_graph|profile_text|do_my_orders|do_swap_options)\(", c.source)], \
    "the logins, the memory text and the read tools are code in the cells"

# the pictures: Emma's graph three times (after the first fact, chat 1, chat 2)
drawn = [c for c in code if re.search(r"^draw\(emma", c.source, re.M)]
assert len(drawn) == 3 and all(any("image/png" in o.get("data", {}) for o in c.outputs) for c in drawn), "three pictures"

# chat 1: five facts through the real write path, each with its quote
assert "a scripted model made the saves" in turn1
facts = cell("b.name AS to, r.quote AS quote, r.thread AS chat")
assert len(re.findall(r"^(Emma|Chloe|Denim Jacket)\s+(FAMILY|WEARS_SIZE|LIKES|FOR)\s", facts, re.M)) == 5, facts
assert facts.count("chat-1") == 5 and "Chloe wears a small" in facts and "formal" not in facts, facts

# chat 2: the old size keeps an end date; the dropped style too
turn2 = cell('chat(agent, "chat-2"')
assert "a scripted model made the saves" in turn2 and "update (ended S)" in turn2 and "ended (kept as history)" in turn2, turn2
changed = cell("RETURN s.name AS likes, r.current AS current, r.until AS until_at")
assert re.search(r"S\s+False\s+[A-Z][a-z]{2} \d\d\s*\n\s*M\s+True", changed), changed
assert re.search(r"outdoor\s+False\s+[A-Z][a-z]{2} \d\d", changed) and re.search(r"casual\s+True", changed), changed

# the four state checks pass
typed_checks = literal("CHECKS = {", "CHECKS")
assert {k: squash(v) for k, v in typed_checks.items()} == {k: squash(ev.CHECKS[k]) for k in ev.STAGE}, \
    "the checks typed in the notebook must be the four stage checks in steps/6_evals.py"
state = cell("CHECKS = {")
assert state.count("PASS  ") == 4 and "to fix" not in state, state
assert cell("db.close()").strip() == "Done.", "the closing cell"

# chat 3 with no model: the scripted model calls the real swap tool, so the next cell prints real reads
turn3 = cell('chat(agent, "chat-3"')   # a new agent object: what it knows comes from the graph
assert "agent = Agent(customer_id=1)" in next(c.source for c in code if 'chat(agent, "chat-3"' in c.source)
before3 = squash(turn3.split("CUSTOMER")[0])
assert "Chloe (sister)" in before3 and "own size: M" in before3, turn3
assert "a scripted model called the swap tool" in turn3 and "nothing to write" in turn3, turn3
read = cell("for query, rows in reads():")
assert read.count("\nMATCH") + read.startswith("MATCH") == 2 and "WEARS_SIZE {current:true}" in read and "IN_STOCK" in read, read
assert re.search(r"Denim Jacket\s+S\s+Chloe\s+M\s+[A-Z][a-z]{2} \d\d", read), read  # the gift, Chloe's current size

# the plan of the read that follows the links: the index on the item id finds the jacket, then one traverse step for each hop
assert sum('CREATE INDEX FOR (i:Item) ON (i.id)' in c.source for c in code) == 1, "the index on the item id"
plan = cell("emma.explain(FOLLOW_LINKS")
assert "Node By Index Scan | (i:Item)" in plan and plan.count("Conditional Traverse") == 2, plan
assert "Label Scan" not in plan, plan
# the read runs two times: after chat 1 (Chloe wears S) and after chat 3 (the same query, now M)
reads_ = [i for i, c in enumerate(code) if 'print_rows(emma.ro_query(FOLLOW_LINKS, {"jacket": jacket_id}))' in c.source]
assert len(reads_) == 2, reads_
assert re.search(r"item\s+gift_for\s+size\s*\n\s*Denim Jacket\s+Chloe\s+S\s*$", out[reads_[0]].strip()), out[reads_[0]]
assert re.search(r"Denim Jacket\s+Chloe\s+M\s*$", out[reads_[1]].strip()), out[reads_[1]]
order_ = [next(i for i, c in enumerate(code) if s in c.source) for s in ('chat(agent, "chat-1"', "emma.explain(FOLLOW_LINKS", 'chat(agent, "chat-2"')]
assert reads_[0] < order_[1] and order_ == sorted(order_) and reads_[1] > order_[2], "read and plan after chat 1; the read again after chat 2"

# the last section: small, text only, two docs links (Liz removed Cognee on 2026-12-09); and no banned name anywhere
last = nb.cells[-1]
assert last.cell_type == "markdown" and last.source.startswith("## Use FalkorDB with other memory tools")
for name in ("graphiti", "mem0"):
    assert f"https://docs.falkordb.com/agentic-memory/{name}" in last.source, name
assert len(last.source.splitlines()) <= 30, "the last section stays small"
whole = "\n".join(c.source for c in nb.cells)
assert not re.search(r"\b(priya|maya|alice|acme|sarah chen)\b", whole + everything, re.I), "a banned name"

# no output line reports a failure. (Not covered here: on a real model error chat() prints one plain
# line, "The model did not answer". That is a real event on stage, not a cell made to fail.)
SHOWS_FAILURE = r"\brejected\b|\brefused\b|\bFAIL\b|\bALARM\b|not saved:"
for must_fail in ("  rejected   family Chloe friend: the quote does not say 'friend'", "// refused: no current filter",
                  "FAIL  No duplicate current edges", "ALARM: 1 candidate", "not saved: 'L' is not"):
    assert re.search(SHOWS_FAILURE, must_fail), must_fail
# cells tagged "guard" show a check doing its job (a card number kept out, another customer's graph refused, and
# one fact with a quote she never said, refused by the write after the turn: Liz, 2026-12-09, "2" to "allow one
# refused fact in the trust lesson"). They are the only exception.
guards = [c for c in code if "guard" in c.metadata.get("tags", [])]
check = next(text(c) for c in guards if 'stage(check_copy, "like", "me", "formal"' in c.source)
assert re.search(r"^rejected \| like formal \| the quote", check, re.M) and "the memory note for the next turn: Not kept from your last turn: like me formal" in check, check
ran = "\n".join(out[i] for i, c in enumerate(code) if "guard" not in c.metadata.get("tags", []))
assert not re.findall(SHOWS_FAILURE, ran), re.findall(SHOWS_FAILURE, ran)

# nothing on screen that the webinar keeps off screen: a traceback, or another company's framework name.
# Numbers are fine: they are measured live in the cells, as the reference notebooks do (Liz, 2026-12-08,
# removing the old "no numbers on stage" rule: "That rule was for a different type of presentation").
OFF_SCREEN = r"Traceback|" + "|".join("lang" + x for x in ("chain", "smith", "graph"))
for must_fail in ("Traceback (most recent call last)", "Lang" + "Graph"):
    assert re.search(OFF_SCREEN, must_fail, re.I), must_fail
for must_pass in ("Call it directly", "took 2.1 s", "$0.05", "0.02 ms", "chat-1"):
    assert not re.search(OFF_SCREEN, must_pass, re.I), must_pass
bad = re.findall(OFF_SCREEN, everything, re.I)
assert not bad, bad
# the cells themselves are on screen too: the same rules for every markdown and code cell
typed = "\n".join(c.source for c in nb.cells)
bad = re.findall(OFF_SCREEN, typed, re.I)
assert not bad, bad
assert not re.search(r"\b1[5-9]\d{11}\b", everything), "a raw epoch time is on screen"
# the contents cell at the top: every link jumps to a heading anchor (scripts/toc.py writes both)
toc = nb.cells[1].source
assert toc.startswith("## Contents"), "run python3 scripts/toc.py webinar.ipynb"
anchors = set(re.findall(r'<a id="([^"]+)"></a>', "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")))
links = re.findall(r"\]\(#([^)]+)\)", toc)
assert links and set(links) <= anchors, set(links) - anchors
assert len(links) == len(anchors - {"contents"}), "a heading has no link in the contents cell"


# part 5, "Keep a long chat small": with no model a scripted summary stands in, so the chart draws and the agent
# keeps the summary: one turn in the long chat, its prompt words with the whole chat and with the summary
SKIP_LINE = "(skipped: this cell needs a model key)"
import replay  # noqa: E402
chart = next(c for c in code if "import matplotlib.pyplot as plt" in c.source and "summary_copy()" in c.source)
assert any("image/png" in o.get("data", {}) for o in chart.outputs), text(chart)
assert cell("long = summary_copy()").startswith("THE SUMMARY\n    (no model key: a scripted summary)")
counts = cell("print(\"the whole chat:\", words(read_chat(long, \"chat-6\")), \"words\")")
assert re.search(r"the whole chat: \d+ words\nsummary \+ last 4 messages: \d+ words", counts), counts
assert "agent.history = chat_in_prompt" in next(c.source for c in code if "def chat_in_prompt(" in c.source)
grew = cell("class PromptWords:")
sizes = [int(n) for n in re.findall(r"^THE (?:WHOLE CHAT|SUMMARY \+ LAST 4): (\d+) words in the prompt$", grew, re.M)]
assert len(sizes) == 2 and sizes[1] < sizes[0], grew
assert squash(grew).count(squash(replay.SIDES[replay.LONG_ASK][2][1])) == 2 and literal("class PromptWords:", "LONG_ASK") == replay.LONG_ASK
# part 4, "Reuse the steps of a run that worked": the runs are saved with no model; the search needs one
assert re.search(r"^#{2,4} Reuse the steps of a run that worked\b", markdown, re.M), "the lesson heading"
assert "| Reuse the steps of a run that worked |" in markdown, "its row in its part's lesson table"
runs_out = cell("SAVE_RUN = ")
assert runs_out.count("worked ") == 3 and runs_out.count("did not work ") == 1, runs_out
assert "swap_options" in runs_out and "save_family then save_size" in runs_out, runs_out
found = cell("FIND_RUN = ")           # with no model: the run found by its words, then the first step without and with it
assert "THE CLOSEST RUN THAT WORKED: 'Can I exchange the gift I bought Chloe?'" in found, found
assert re.search(r"WITHOUT THE RUN\n\s+tools called: swap_options \{\"item\": \"present\"\}\n\s+tool result: no 'present' in the orders", found), found
assert re.search(r"WITH THE RUN\n\s+tools called: swap_options \{\"item\": \"denim jacket\"\}\n\s+tool result: Denim Jacket bought in S", found), found
assert literal("FIND_RUN = ", "message") == replay.RUN_ASK
# part 4, "The agent's own steps are memory too": the same question without and with the saved steps, through run_turn
sides = cell("STEPS_ASK = ")
assert "swap_options {\"item\": \"denim jacket\"}" in sides.split("WITHOUT THE STEPS")[0], sides
for _, reply in replay.SIDES[replay.STEPS_ASK][1:]:
    assert squash(reply[1]) in squash(sides), (reply, sides)
assert literal("STEPS_ASK = ", "STEPS_ASK") == replay.STEPS_ASK
# part 5, "Past examples steer the next answer": found by their words with no model, then without and with them
shots = cell("CLOSE_BY_WORDS = ")
assert shots.count("- Customer: ") == 2 and "save nothing" in shots, shots
for _, reply in replay.SIDES[replay.PRICE_ASK][1:]:
    assert squash(reply[1]) in squash(shots), (reply, shots)
heads4 = [re.sub(r"^#+ ", "", line) for c in nb.cells if c.cell_type == "markdown"
          for line in c.source.splitlines()[:1] if re.match(r"#{2,4} ", line)]
heads4 = [re.sub(r'\s*<a id="[^"]*"></a>$', "", h) for h in heads4]
steps_at = heads4.index("The agent's own steps are memory too")
assert heads4[steps_at + 1] == "Reuse the steps of a run that worked", heads4[steps_at:steps_at + 2]

# part 7, "Score the agent's memory, three runs per case": right after the tool tests, the five cases of
# steps/7_behavior_evals.py with the same checks, three runs each; with no model the loop prints the skip line
SCORE = "Score the agent's memory, three runs per case"
p7 = heads4.index("7. How to trust it")
assert heads4[p7 + 2:p7 + 4] == ["Test which tool the agent picks", SCORE], heads4[p7:p7 + 4]
assert f"| {SCORE} |" in markdown, "its row in its part's lesson table"
at = next(i for i, c in enumerate(nb.cells) if c.source.startswith(f"### {SCORE}"))
lesson = nb.cells[at:at + 4]
assert [c.cell_type for c in lesson] == ["markdown", "code", "code", "markdown"], [c.cell_type for c in lesson]
assert "This runs on a copy of Emma's graph." in lesson[0].source and "In the output, look for" in lesson[0].source
assert lesson[3].source.startswith("**Use it when**") and "It costs" in lesson[3].source, lesson[3].source
cases_out = cell("CHAT_FACTS = ")
behavior = __import__("7_behavior_evals")
for name, message, _ in behavior.CASES:      # the same five cases and messages as the script
    assert re.search(re.escape(name) + r"\s+" + re.escape(message), cases_out), (name, cases_out)
assert "graph.ro_query(DISCOUNT)" in lesson[1].source and "scores.ro_query(CHAT_FACTS)" in lesson[2].source
assert "lesson_copy(emma" in lesson[2].source and "RUNS_PER_CASE = 3" in lesson[1].source
assert cell('lesson_copy(emma, "user_c1_scores")').strip() == SKIP_LINE

# part 1: 1,000 customer graphs, made with GRAPH.COPY, timed, read, and deleted in the same cell
scale = cell('names = [f"user_c_scale{n}" for n in range(1, 1001)]')
assert re.search(r"^1000 customer graphs made in \d+\.\d s$", scale, re.M), scale
assert re.search(r"one read in user_c_scale500: Gift Card, server [\d.]+ ms, app [\d.]+ ms", scale), scale
# part 2: the full-text index on item names finds an item with a typo; part 3: the same, through the agent's swap tool
assert sum('CREATE FULLTEXT INDEX FOR (i:Item) ON (i.name)' in c.source for c in code) == 1, "the index on item names"
typo = cell('find_items(emma_reader, "denim jackt")')
assert "the search: %denim% %jackt%" in typo and re.search(r"i1\s+Denim Jacket", typo), typo
tool = cell('json.dumps({"item": "denim jackt"})')
assert tool.startswith("Denim Jacket bought in S, a gift for Chloe, who wears M now."), tool
assert not [c for c in code if '"i1"' in c.source], "no item id typed by hand: find_items finds it by name"
# parts 5 and 6: the agent object keeps what it learns
assert cell("def find_by_meaning(").strip() == SKIP_LINE
assert "agent.find = find_by_meaning" in next(c.source for c in code if "def find_by_meaning(" in c.source)

# the erase, in three cells: her words are in no text or list, and the embedding of a changed text is gone too
erased = "".join(cell(step) for step in ("erase = erase_copy()                                  # a new copy",
                                         "# 2. her words, in every other text and list", "# 3. what the model wrote about them"))
assert "her words are in no text or list" in erased and "embeddings of those texts left: 0" in erased, erased
assert re.search(r"embeddings deleted [1-9]", erased), erased
# the counts the text states, the lesson tables; no graph left behind
notebook_checks.check_text(nb, n_tools=8)
notebook_checks.check_graphs(nb, GRAPHS_BEFORE, store.admin_db().list_graphs())
print(f"OK: {len(code)} code cells ran with no model; the output is as the webinar shows it")
