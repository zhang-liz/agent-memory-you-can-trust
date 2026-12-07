"""Run webinar.ipynb from top to bottom with no model, and check what each part prints.

    uv run --group notebook python tests/test_notebook.py

It never calls a model: it sets NB_NO_MODEL=1 for the kernel, even when .env has a key.
It resets Emma's and Bob's graphs (user_c1, user_c2). Before a show, run `stage.py prep` again.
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

# Failure 1: the code views show the real code; one save is staged and four are refused
views = cell('src("steps/memory.py", "def save_size")')
assert 'Size = Literal["XS", "S", "M", "L", "XL"]' in views and "def save_size(" in views and "def like_style(" in views
assert "one-off need" in views, "the like_style docstring is the point of this view"
assert "def check_write(" in cell("src(M.check_write)")
sys.path.insert(0, str(ROOT))
import nb as helpers  # noqa: E402  (no model: NB_NO_MODEL is set above)
assert any(f"> {helpers.CHAT1}" in c.source for c in nb.cells if c.cell_type == "markdown"), \
    "the notebook quotes Emma's chat 1 message; it must match CHAT1 in steps/agent_live.py"
door = cell('"door-demo"').splitlines()
door = [line for line in door if line.startswith(("staged", "not saved"))]
assert len(door) == 5 and door[0].startswith("staged: size me M"), door
assert "is not in the customer's last message" in door[1] and "does not say 'L'" in door[2], door
assert "does not look like a person's name" in door[3] and "is not a known person" in door[4], door
assert re.search(r"size\s+me\s+M\s+I wear a medium\s+staged", cell("MATCH (c:Candidate)\n"))

# chat 1: five facts through the real write path, each with its quote; no "likes formal"
chat1 = cell('say(EMMA, "chat-1", CHAT1)')
assert "staged 5 · promoted 5" in chat1 and "ALARM" not in chat1, chat1
facts = cell("RETURN a.name AS from, type(r) AS fact, b.name AS to")
assert len(re.findall(r"^\s+(Emma|Chloe|Denim Jacket)\s+(FAMILY|WEARS_SIZE|LIKES|FOR)\s", facts, re.M)) == 5, facts
assert re.search(r"likes_formal\s*\n\s+0\s*$", facts, re.M), facts
receipt = cell("r.quote AS quote, r.thread AS chat")
assert receipt.count("chat-1") == 5 and "Chloe wears a small" in receipt and "candidate" in receipt, receipt
assert len(re.findall(r"chat-1\s+[0-9a-f]{12}\s*$", receipt, re.M)) == 5, receipt

# Failure 2: the old size keeps an end date; a read with no current filter is refused
chat2 = cell('say(EMMA, "chat-2", CHAT2)')
assert "update (ended S)" in chat2 and "ended (kept as history)" in chat2, chat2
sizes = cell("r.until AS until_at ORDER BY r.since")
assert re.search(r"S\s+False\s+[A-Z][a-z]{2} \d\d\s*\n\s+M\s+True", sizes), sizes
refusal = cell("M.missing_current(q)")
assert "without the current filter" in refusal and refusal.splitlines()[-1] == "ok: the query may run", refusal

# Failure 3: the bad call is refused for the right reason; the checks pass, fail on the bug, pass again
replay = cell("promote_now(cid)")
assert "rejected" in replay and "does not say 'friend'" in replay, replay
runs = [out[i] for i, c in enumerate(code) if "checks()" in c.source]
assert len(runs) == 3 and runs[0].count("PASS  ") == 4 and "FAIL" not in runs[0], runs[0]
assert "FAIL  No duplicate current edges" in runs[1] and runs[1].count("PASS  ") == 3, runs[1]
assert runs[2].count("PASS  ") == 4 and "FAIL" not in runs[2], runs[2]

# what the graph adds: the code views
login = cell('src("steps/agent.py", "def build_agent", n=6)')
assert "def build_agent(customer_id: int):" in login and "graph_name(customer_id)" in login, login
assert "database=graph" in login and "import" not in login, "the view ends on the chat saver line"
assert "def do_ask_memory(" in cell("src(M.do_ask_memory)")
rule = cell('login_rule("reader")').strip()
assert rule.startswith("user reader on") and "+graph.ro_query" in rule and "-@all" in rule and ">" not in rule, rule

# recovery puts Emma's graph back with no model
assert "as it is after chat-1" in cell('recover("chat-1")') and "as it is after chat-2" in cell('recover("chat-2")')

# with no model, the other model cells say so and nothing else
for snippet in ('say(EMMA, "chat-3", SWAP)', 'say(EMMA, "chat-5", OPEN_Q)', 'say(BOB, "chat-1", GIFTS_Q)',
                'say(EMMA, "chat-4", UNKNOWN)'):
    assert "skipped: this cell needs a model key" in cell(snippet), snippet
assert "skipped" in cell("behavior()")

# nothing on screen that the webinar keeps off screen
# (the word "Call" alone is fine: the save tool's own docstring says "Call it directly")
OFF_SCREEN = (r"\b\d+(?:\.\d+)?[ ]?(?-i:ms|s|sec|secs|seconds?)\b|latency|\b\d[\d,.]*\s+(?:\w+[ _])?(?:tokens?|calls?)\b"
              r"|\$\d|\bUSD\b|langchain|langsmith|langgraph|Traceback")
for must_fail in ("took 2.1 s", "3 seconds", "12 ms", "0.05 USD", "$0.05", "1200 input_tokens", "5 model calls", "LangGraph"):
    assert re.search(OFF_SCREEN, must_fail, re.I), must_fail
for must_pass in ("Call it directly", "WEARS_SIZE  S", "S     False    Dec 06", "staged 5 · promoted 5", "chat-1"):
    assert not re.search(OFF_SCREEN, must_pass, re.I), must_pass
bad = re.findall(OFF_SCREEN, everything, re.I)
assert not bad, bad
assert not re.search(r"\b1[5-9]\d{11}\b", everything), "a raw epoch time is on screen"
print(f"OK: {len(code)} code cells ran with no model; the output is as the webinar shows it")
