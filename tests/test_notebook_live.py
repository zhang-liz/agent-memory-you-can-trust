"""Run webinar-live.ipynb (the short notebook for the live webinar) from top to bottom with no model, and check it.

    uv run --group notebook python tests/test_notebook_live.py

It never calls a model: it sets NB_NO_MODEL=1 for the kernel. It resets Emma's and Bob's graphs.
Checks: it runs clean; six parts, each led by its question, with a picture, a jump bar, a "where you are" line,
a recap and a bridge to the next question; the agent reads with fixed queries (read_facts, my_gifts), and no
query is written by the model; the agent cells are the code in steps/agent_local.py, steps/agent.py and
steps/memory.py; every cell that calls the chat model gets a scripted reply; the token cell prints tokens;
no failure words outside the "guard" cells; no banned words; no graph left behind.
webinar-live.ipynb is built from webinar.ipynb by scripts/make_live.py; this test is the check of that build.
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
sys.path.insert(0, str(ROOT / "steps"))
sys.path.insert(0, str(ROOT / "tests"))
import notebook_checks  # noqa: E402
import replay  # noqa: E402
import store  # noqa: E402

nb = nbformat.read(ROOT / "webinar-live.ipynb", as_version=4)
assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code"), "commit the notebook with its outputs cleared"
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
out = {i: text(c) for i, c in enumerate(code)}
everything = "\n".join(out.values())
typed = "\n".join(c.source for c in nb.cells)
markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")


def cell(snippet):
    hits = [i for i, c in enumerate(code) if snippet in c.source]
    assert len(hits) == 1, (snippet, hits)
    return out[hits[0]]


def squash(s):
    return " ".join(s.split())


# short: about 50 code cells
assert len(code) <= 52, len(code)

# six parts, each led by its question, then the recap; each recap ends with the bridge to the next question
QUESTIONS = ["Where does each customer's memory live?", "How does the agent read and write memory?",
             "Does it remember, across chats and when a fact changes?", "How does it find the right fact?",
             "How do we keep the prompt small?", "Can we trust what it remembers?"]
heads = [re.sub(r'\s*<a id="[^"]*"></a>$', "", line) for c in nb.cells if c.cell_type == "markdown"
         for line in c.source.splitlines() if line.startswith("## ") and not line.startswith("## Contents")]
assert heads == [f"## {n}. {q}" for n, q in enumerate(QUESTIONS, 1)] + ["## What we built"], heads
assert all(f"{n}. {q}" in nb.cells[0].source for n, q in enumerate(QUESTIONS, 1)), "the overview lists the questions"
recaps = [c.source for c in nb.cells if c.cell_type == "markdown" and c.source.startswith("**What you built**")]
assert len(recaps) == 6, len(recaps)
for n, recap in enumerate(recaps):
    bridge = squash(recap.split("[Back to contents]")[0].strip().split("\n\n")[-1])
    if n < 5:   # this part's answer, then "so" or "but", then the next question
        assert bridge.endswith("?") and re.search(r"\b(So|But)\b", bridge), (n, bridge)
    else:
        assert bridge.endswith("Here is what we built."), bridge
toc = nb.cells[1].source
assert toc.startswith("## Contents"), "run python3 scripts/toc.py webinar-live.ipynb"
anchors = set(re.findall(r'<a id="([^"]+)"></a>', markdown))
links = re.findall(r"\]\(#([^)]+)\)", toc)
assert links and set(links) <= anchors and len(links) == len(anchors - {"contents"}), set(links) ^ anchors
notebook_checks.check_navigation(nb, ROOT, pictures="live_part")
bar = next(line for line in markdown.splitlines() if line.startswith("[Contents](#contents) · "))
for name in ("Set up FalkorDB", "Build the agent", "Talk to it", "Find it", "Keep the prompt small", "Trust it", "Recap"):
    assert name in bar, (name, bar)
assert "[webinar.ipynb](webinar.ipynb)" in nb.cells[-1].source and "the full notebook" in markdown.lower()

# no query written by the model: fixed read tools in its place
for gone in ("ask_memory", "write_query", "run_model_query", "CYPHER_PROMPT", "SCHEMA"):
    assert gone not in typed + everything, gone
listed = cell("for tool in WRITE_TOOLS + READ_TOOLS:")
assert len(re.findall(r"^\w+\(", listed, re.M)) == 9, listed
for tool in ("my_orders()", "swap_options(item)", "my_gifts(which)", "read_facts(person, fact, when)"):
    assert tool in listed, (tool, listed)
assert "fact : ['size', 'style', 'family']" in listed and "when : ['now', 'history']" in listed, listed
assert "read_facts" in next(c.source for c in code if 'PROMPT = """' in c.source), "the prompt names the fixed reads"

# the agent runs the code in the cells: each step is the same text as in steps/; only approved plumbing is called
FIXED_READS = "Fact When Gifts PEOPLE READ_FACTS fixed_read ROLE_WORDS who SAID day facts_text GIFTS do_my_gifts".split()
MODEL_QUERY = set("""SCHEMA CYPHER_PROMPT write_query FACT_EDGES MEMORY_LABELS MEMORY_EDGES PRIVATE REL BARE INNER NODE
                     CLAUSE_END strip_strings edges_have_a_type passed_on memory_labels_only aliases returns_both
                     filters_current edges_in_schema QUERY_RULES missing_current plain run_model_query
                     do_ask_memory""".split())
LIVE_STEPS = {"memory": [n for n in notebook_checks.STEPS["memory"] if n not in MODEL_QUERY] + FIXED_READS,
              "agent": [n for n in notebook_checks.STEPS["agent"] if n not in ("ask_memory", "PROMPT", "Turn", "READ_TOOLS",
                                                                            "run_turn", "Agent")],
              "agent_local": ["PROMPT", "Turn", "my_gifts", "read_facts", "READ_TOOLS", "run_turn", "Agent"],
              "llm": ["MoneyStop"]}
notebook_checks.check_same_text(nb, ROOT / "steps", steps=LIVE_STEPS)
notebook_checks.check_repo_calls(nb)
loop = next(c.source for c in code if "def run_turn(" in c.source)
for step in ("# 1. BEFORE the message: read memory", "# 2. the model works, one tool call at a time",
             "# 3. AFTER the turn: write the staged facts"):
    assert step in loop, step
for name in ("def print_rows(", "def print_table(", "def chat(", "def stage(", "WRITE_LIKE = "):
    assert len([c for c in code if name in c.source]) == 1, f"one cell defines {name}"

# 1. FalkorDB: 1,000 graphs and a timed read; the store's data; the read-only login
scale = cell('names = [f"user_c_scale{n}" for n in range(1, 1001)]')
assert re.search(r"^1000 customer graphs made in \d+\.\d s$", scale, re.M), scale
assert re.search(r"one read in user_c_scale500: Gift Card, server [\d.]+ ms, app [\d.]+ ms", scale), scale
assert "user_c1 loaded: Emma" in cell("for query in LOAD:") and "Denim Jacket" in cell("def dates(text):")
assert "### Cypher in one minute" in markdown and "### The data model" in markdown

# 2. the fact saved by hand, staged then promoted
by_hand = cell("cid = stage(emma,")
assert re.search(r"like\s+casual\s+I like casual stuff\s+staged", by_hand) and by_hand.rstrip().endswith("promoted"), by_hand

# 3. chat 1: five facts, one call each; the guard cell refuses a fact she never said; the card number is masked
said = {t: re.search(rf'chat\(agent, "{t}",\s*((?:"[^"]*"\s*)+)\)', typed) for t in ("chat-1", "chat-2", "chat-3")}
import agent_live as live  # noqa: E402
assert [squash("".join(re.findall(r'"([^"]*)"', said[t].group(1)))) for t in said] == [live.CHAT1, live.CHAT2, live.SWAP]
turn1 = cell('chat(agent, "chat-1"')
assert turn1.count("AGENT calls the tool ") == 5 and turn1.count("staged: ") == 5 and "a scripted model made the saves" in turn1
guards = [c for c in code if "guard" in c.metadata.get("tags", [])]
assert len(guards) == 2, len(guards)
check = cell('stage(check_copy, "like", "me", "formal"')
assert re.search(r"^rejected \| like formal \| the quote", check, re.M) and "Not kept from your last turn" in check, check
masked = cell("def private_reason(text):")
assert "My card is [card number]" in masked and "write to me at [email]" in masked, masked
# chat 2: the old size ends; chat 3: a new agent reads the new size before the first message
turn2 = cell('chat(agent, "chat-2"')
assert "update (ended S)" in turn2 and "ended (kept as history)" in turn2, turn2
turn3 = cell('chat(agent, "chat-3"')
assert "Messages in chat 3 before this one: 0" in turn3 and "Chloe (sister)" in squash(turn3.split("CUSTOMER")[0]), turn3
assert "Chloe, who wears M now" in turn3, turn3
assert len([c for c in code if re.search(r"^draw\(emma", c.source, re.M)]) == 2
# memory off, memory on: two answers from real reads
sides = cell('("memory off", Agent(customer_id=9))')
off, on = sides.split("MEMORY ON")
assert off.startswith("MEMORY OFF") and "no 'denim jacket' in the orders" in off and "Chloe, who wears M now" in on, sides

# 4. find it: a typo, by meaning (needs embeddings), on a date
assert re.search(r"i1\s+Denim Jacket", cell('print("the search:", search_words("denim jackt"))'))
assert cell("def find_by_meaning(").startswith("by name:    []")
as_of = cell("AS_OF = ")
before, now = as_of.split("\nNow")
assert re.search(r"Chloe\s+WEARS_SIZE\s+S", before) and re.search(r"Chloe\s+WEARS_SIZE\s+M", now), as_of

# 5. keep the prompt small: tokens, measured, stored vs sent, and the ratio
tok = cell("ENCODING = tiktoken")
stored = int(re.search(r"^stored in the graph: (\d+) tokens$", tok, re.M).group(1))
sent = int(re.search(r"^sent in the prompt:  (\d+) tokens$", tok, re.M).group(1))
ratio = float(re.search(r"^the prompt holds ([\d.]+) times fewer tokens$", tok, re.M).group(1))
assert sent < stored and abs(ratio - stored / sent) < 0.06, (stored, sent, ratio)
assert re.search(r"tokenizer: \w+", tok) and "characters" not in tok, tok
assert "the model's tools: [('stock_report'" in tok and "get_result" in tok.split("the model's tools:")[1], tok

# 6. trust it: Bob's graph refused for Emma's login; the score, five cases, three runs each
assert "Bob's graph, refused" in cell('c1.select_graph("user_c2")')
assert "agent_c1" not in cell('db.connection.execute_command("ACL", "DELUSER", "agent_c1")\nprint')
score = cell("CHAT_FACTS = ")
for message in (live.SWAP, live.UNKNOWN, replay.STYLES_Q, live.GIFTS_Q, replay.RULE_Q):
    assert message in score, message
assert "all cases: passed 15 of 15" in score and "(no model key: scripted replies" in score, score

# every cell that calls the chat model has a scripted reply: the only skip line is the search by meaning (embeddings)
assert everything.count(replay.SKIPPED) == 1 and replay.SKIPPED in cell("def find_by_meaning("), everything.count(replay.SKIPPED)
assert "(no model key: a scripted" in turn1 + turn2 + turn3 + sides + tok

# the words: no failure outside the guard cells, no traceback, no dashes, no "walk", no company names, no words that
# make a part lesser
SHOWS_FAILURE = r"\brejected\b|\brefused\b|\bFAIL\b|\bALARM\b|not saved:"
ran = "\n".join(out[i] for i, c in enumerate(code) if "guard" not in c.metadata.get("tags", []))
assert not re.findall(SHOWS_FAILURE, ran), re.findall(SHOWS_FAILURE, ran)
assert "Traceback" not in everything
assert not re.search(r"walk", typed + everything, re.I), "say follow the links, not walk"
assert not re.search("[–—]", typed + everything), "no en or em dashes"
OTHER_COMPANIES = r"\b(" + "|".join(["OpenAI", "Neo4j", "Vercel", "Graphiti", "Mem0", "Cognee", "Zep", "Letta", "Anthropic",
                                     "Google"] + ["Lang" + x for x in ("Chain", "Graph", "Smith")]) + r")\b"
assert not re.findall(OTHER_COMPANIES, markdown, re.I), re.findall(OTHER_COMPANIES, markdown, re.I)
prose = re.sub(r"`[^`]*`|\[[^\]]*\]\([^)]*\)", "", markdown)          # not inside code or links (OPTIONAL MATCH)
LESSER = r"\b(optional|take-home|take home|skip|skipped|side (?:part|lesson|quest|note|step))\b"
assert not re.findall(LESSER, prose, re.I), re.findall(LESSER, prose, re.I)
assert not re.search(r"\b(priya|maya|alice|acme|sarah chen)\b", typed + everything, re.I), "a banned name"
assert cell("db.close()").strip() == "Done."

# the counts the text states; no graph left behind
notebook_checks.check_text(nb, n_tools=9, lesson_parts=None)
notebook_checks.check_graphs(nb, GRAPHS_BEFORE, store.admin_db().list_graphs())
print(f"OK: {len(code)} code cells of webinar-live.ipynb ran with no model; six parts, fixed reads, tokens measured")
