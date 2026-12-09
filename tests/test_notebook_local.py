"""Run webinar-local.ipynb (the local model copy) from top to bottom with no model, and check it.

    uv run --group notebook python tests/test_notebook_local.py

It never calls a model: it sets NB_NO_MODEL=1 for the kernel. It resets Emma's and Bob's graphs.
Checks: it runs clean; the agent reads with fixed queries (read_facts, my_gifts) in place of ask_memory;
the agent cells are the code in steps/agent_local.py, steps/agent.py and steps/memory.py; the local model
setup (qwen3.5:9b by default); no dollar lines; the contents links, parts 4-8, the pictures and links between parts, and the new lessons of
webinar.ipynb; no failure words outside the two "guard" cells; no "walk".
webinar-local.ipynb is built from webinar.ipynb by make_local.py; this test is the check of that build.
"""
import os
import pathlib
import re
import sys
from typing import Literal

import nbformat
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["NB_NO_MODEL"] = "1"  # the kernel gets this environment
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "steps"))
import memory  # noqa: E402

nb = nbformat.read(ROOT / "webinar-local.ipynb", as_version=4)
assert all(not c.get("outputs") for c in nb.cells if c.cell_type == "code"), "commit the notebook with its outputs cleared"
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
out = {i: text(c) for i, c in enumerate(code)}
everything = "\n".join(out.values())
typed = "\n".join(c.source for c in nb.cells)
PART4 = next(i for i, c in enumerate(nb.cells) if c.cell_type == "markdown" and c.source.startswith("## 4."))
core = [c for c in nb.cells[:PART4] if c.cell_type == "code"]


def cell(snippet):
    hits = [i for i, c in enumerate(code) if snippet in c.source]
    assert len(hits) == 1, (snippet, hits)
    return out[hits[0]]


# the fixed read tools in place of ask_memory; a query the model writes is only the approval lesson's
assert "ask_memory" not in typed + everything, "the local notebook has no ask_memory"
listed = cell("for tool in WRITE_TOOLS + READ_TOOLS:")
assert len(re.findall(r"^\w+\(", listed, re.M)) == 9, listed
for tool in ("my_orders()", "swap_options(item)", "my_gifts(which)", "read_facts(person, fact, when)"):
    assert tool in listed, (tool, listed)
seen = cell("for field, rule in spec(tool)")
assert "fact : ['size', 'style', 'family']" in seen and "when : ['now', 'history']" in seen, seen
assert not [c for c in core if re.search(r"write_query\(|run_model_query\(", c.source)], "parts 1-3: the model writes no query"
lesson = cell('answer = "y"')
assert "check: passed" in lesson and re.search(r"Chloe\s+M", lesson), lesson

# the fixed queries typed in the cells are the ones the repo runs
typed_reads = {"Literal": Literal}
exec(next(c.source for c in code if 'PEOPLE = """' in c.source), typed_reads)
assert typed_reads["READ_FACTS"] == memory.READ_FACTS, "the fixed read queries must be memory.py's"

# each line of the agent cells is a line of the repo's agent code, so the notebook and the repo cannot drift
repo_lines = {line.strip() for f in ("agent.py", "agent_local.py", "memory.py")
              for line in (ROOT / "steps" / f).read_text().splitlines()}
NOTEBOOK_ONLY = ("for tool in WRITE_TOOLS + READ_TOOLS:", 'print(f"{tool.__name__}(', "agent = Agent(customer_id=1)",
                 "print(textwrap.fill(profile_text(emma_reader), 100))")
for marker in ('PROMPT = """', 'SAVE_MESSAGE = """', "class Turn:", "def save_size(", "def profile_text(", 'PEOPLE = """',
               "def my_orders(", "def swap_options(", "def read_facts(", "def arguments(tool):",
               "def run_turn(agent, chat_id, message):", "class Agent:"):
    built = [c.source for c in code if marker in c.source]
    assert len(built) == 1, f"one cell builds {marker!r}"
    for line in built[0].splitlines():
        assert line.strip() in repo_lines or line.strip().startswith(NOTEBOOK_ONLY), f"not in the repo: {line!r}"
assert "read_facts" in next(c.source for c in code if 'PROMPT = """' in c.source), "the prompt names the fixed reads"

# the agent runs the code in the cells: each step, the fixed reads too, is the same text as in steps/; the cells
# call no other repo code than the approved plumbing. The query the model writes is only the approval lesson's.
FIXED_READS = "Fact When Gifts PEOPLE READ_FACTS fixed_read ROLE_WORDS who SAID day facts_text GIFTS do_my_gifts".split()
LOCAL_STEPS = {"memory": [n for n in notebook_checks.STEPS["memory"] if n != "do_ask_memory"] + FIXED_READS,
               "agent": [n for n in notebook_checks.STEPS["agent"] if n not in ("ask_memory", "PROMPT", "Turn", "READ_TOOLS",
                                                                             "run_turn", "Agent")],
               "agent_local": ["PROMPT", "Turn", "my_gifts", "read_facts", "READ_TOOLS", "run_turn", "Agent"],
               "llm": []}
notebook_checks.check_same_text(nb, ROOT / "steps", steps=LOCAL_STEPS)
notebook_checks.check_repo_calls(nb)
approval = next(i for i, c in enumerate(nb.cells) if c.source.startswith("### A person approves a query the model wrote"))
assert all(i > approval for i, c in enumerate(nb.cells) if c.cell_type == "code" and "def write_query(" in c.source)

# the chats ran through the real tools: chat 3 read Chloe's size now
read = cell("for query, rows in reads():")
assert re.search(r"Denim Jacket\s+S\s+Chloe\s+M", read), read

# the words on screen: no "walk", no dashes, no failure outside the guard cells, no traceback
assert not re.search(r"walk", typed + everything, re.I), "say follow the links, not walk"
assert not re.search("[–—]", typed), "no en or em dashes"
SHOWS_FAILURE = r"\brejected\b|\brefused\b|\bFAIL\b|\bALARM\b|not saved:"
ran = "\n".join(out[i] for i, c in enumerate(code) if "guard" not in c.metadata.get("tags", []))
assert not re.findall(SHOWS_FAILURE, ran), re.findall(SHOWS_FAILURE, ran)
assert "Traceback" not in everything

# the local model: set in the setup cell, the only cell that names the tool to install; free, so no dollar lines
setup = code[0].source
assert 'os.getenv("LOCAL_MODEL", "qwen3.5:9b")' in setup and "localhost:11434" in setup, setup
assert "llm.NAME =" not in typed, "llm.py keeps a tag such as qwen3.5:9b whole"
assert [c for c in nb.cells if "ollama" in c.source.lower()] == [code[0]], "the tool to install is named in the setup cell only"
# (fixed_read prints its query values as "$person = 'me'": a Cypher parameter, not a price)
assert not re.search(r"\$\d|\$\{(?!k\})|at most \$|dollar|price ceiling|budget\.", typed + everything), "no dollar lines"
assert not re.search(r"ornith", typed, re.I)
COST = "### What a run costs"
at = next(i for i, c in enumerate(nb.cells) if c.source.startswith(COST))
assert "tokens and seconds" in nb.cells[at].source and '"seconds": round(time.time() - started, 1)' in nb.cells[at + 2].source

# today's webinar.ipynb is all here: the contents links, parts 4-8, the pictures and links between parts, the chart, the new lessons
toc = nb.cells[1].source
assert toc.startswith("## Contents"), "run python3 scripts/toc.py webinar-local.ipynb"
anchors = set(re.findall(r'<a id="([^"]+)"></a>', "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")))
links = re.findall(r"\]\(#([^)]+)\)", toc)
assert links and set(links) <= anchors and len(links) == len(anchors - {"contents"}), set(links) ^ anchors
notebook_checks.check_navigation(nb, ROOT)
heads = [re.sub(r'\s*<a id="[^"]*"></a>$', "", line) for c in nb.cells if c.cell_type == "markdown"
         for line in c.source.splitlines() if line.startswith("## ") and not line.startswith("## Contents")]
assert [h.split(".")[0] for h in heads[:8]] == [f"## {n}" for n in range(1, 9)], heads
SKIP_LINE = "(skipped: this cell needs a model on this machine)"
chart = next(c for c in code if "import matplotlib.pyplot as plt" in c.source and "summary_copy()" in c.source)
assert any("image/png" in o.get("data", {}) for o in chart.outputs), text(chart)   # a scripted summary with no model
# the search tool: the full-text index on item names, a typo through the agent's swap tool, and no item id typed
assert re.search(r"i1\s+Denim Jacket", cell('find_items(emma_reader, "denim jackt")'))
assert cell('json.dumps({"item": "denim jackt"})').startswith("Denim Jacket bought in S, a gift for Chloe, who wears M now.")
assert not [c for c in code if '"i1"' in c.source], "find_items finds the item id by name"
# before and after, with no model: both sides print, and the agent keeps the summary (fewer words in the prompt)
assert "WITHOUT THE STEPS" in cell("STEPS_ASK = ") and "WITH THE STEPS" in cell("STEPS_ASK = ")
assert re.search(r"WITH THE RUN\n\s+tools called: swap_options", cell("FIND_RUN = "))
assert "WITHOUT THE EXAMPLES" in cell("CLOSE_BY_WORDS = ") and "WITH THE EXAMPLES" in cell("CLOSE_BY_WORDS = ")
sizes = [int(n) for n in re.findall(r"^(?:the whole chat|summary \+ last 4 messages): (\d+) words$", cell('print("the whole chat:"'), re.M)]
assert len(sizes) == 2 and sizes[1] < sizes[0], sizes
assert re.search(r"^1000 customer graphs made in", cell('names = [f"user_c_scale{n}" for n in range(1, 1001)]'), re.M)
markdown = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
for lesson in ("Reuse the steps of a run that worked", "Score the agent's memory, three runs per case"):
    assert re.search(rf"^### {re.escape(lesson)}\b", markdown, re.M) and f"| {lesson} |" in markdown, lesson
runs_out = cell("SAVE_RUN = ")
assert runs_out.count("worked ") == 3 and runs_out.count("did not work ") == 1 and "read_facts" in runs_out, runs_out
cases_out = cell("CHAT_FACTS = ")
behavior = __import__("7_behavior_evals")
for name, message, _ in behavior.CASES:
    assert re.search(re.escape(name) + r"\s+" + re.escape(message), cases_out), (name, cases_out)
assert cell('lesson_copy(emma, "user_c1_scores")').strip() == SKIP_LINE
for name in ("def print_rows(", "def print_table(", "def chat("):
    assert len([c for c in code if name in c.source]) == 1, f"one cell defines {name}"
last = nb.cells[-1].source
assert last.startswith("## Use FalkorDB with other memory tools")
assert all(f"https://docs.falkordb.com/agentic-memory/{n}" in last for n in ("graphiti", "mem0")), last
# the counts the text states, the lesson tables; no graph left behind
notebook_checks.check_text(nb, n_tools=9)
notebook_checks.check_graphs(nb, GRAPHS_BEFORE, store.admin_db().list_graphs())
print(f"OK: {len(code)} code cells of webinar-local.ipynb ran with no model; fixed reads in place of ask_memory")
