"""examples/minimal_memory_agent.py runs with no model key, against the test database, and leaves no graph.

    uv run python tests/test_example.py
"""
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "steps"))
from store import admin_db  # noqa: E402

NAME = "user_c999990"   # USER_ID in the example
db = admin_db()


def clear():
    if NAME in db.list_graphs():
        db.select_graph(NAME).delete()


clear()
try:
    env = {**os.environ, "OPENAI_API_KEY": ""}      # no key: the example runs its no-model path
    run = subprocess.run([sys.executable, str(ROOT / "examples" / "minimal_memory_agent.py")], env=env,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and not run.stderr, run.stderr
    out = run.stdout
    assert out.startswith("No OPENAI_API_KEY: set it"), out
    assert "-> staged: size me M" in out and "-> staged: like me outdoor" in out, out
    written = next(line for line in out.splitlines() if line.startswith("written after the turn: ["))
    assert "'promoted: size me M'" in written and "'promoted: like me outdoor'" in written, out   # same ms: any order
    assert "From memory: customer Customer, own size M, people none." in out, out   # the new chat read the memory
    g = db.select_graph(NAME)
    assert g.ro_query("MATCH (:Person {me:true})-[r:WEARS_SIZE {current:true}]->(:Size {name:'M'}) "
                      "RETURN r.quote").result_set == [["I wear a medium"]]
    assert g.ro_query("MATCH (c:Candidate) WHERE c.status <> 'promoted' RETURN count(c)").result_set == [[0]]
    lines = (ROOT / "examples" / "minimal_memory_agent.py").read_text().splitlines()
    imports = {line.split()[1] for line in lines if line.startswith(("import ", "from "))}
    imports |= {line.split()[1] for line in lines if line.strip().startswith("from openai")}
    assert imports <= {"json", "os", "sys", "time", "uuid", "falkordb", "openai"}, imports
finally:
    clear()
print("OK: the example ran with no model key, staged two facts, wrote them after the turn, and read them back")
