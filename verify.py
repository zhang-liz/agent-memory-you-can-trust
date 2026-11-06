"""Check your setup before the steps. Prints OK or FAIL with a fix for each check.
    uv run python verify.py
"""
import importlib.metadata as md
import os
import sys

from dotenv import load_dotenv

load_dotenv()
ok = True


def check(name, fn, fix):
    global ok
    try:
        detail = fn()
        print(f"OK    {name}" + (f" ({detail})" if detail else ""))
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"FAIL  {name}: {type(e).__name__}: {e}\n      fix: {fix}")


def pins():
    want = {"langchain": "1.4.9", "langgraph": "1.2.20", "langchain-falkordb": "0.2.0", "langchain-openai": "1.7.4"}
    got = {k: md.version(k) for k in want}
    bad = {k: v for k, v in got.items() if v != want[k]}
    assert not bad, f"unexpected versions {bad}"
    return ", ".join(f"{k} {v}" for k, v in got.items())


def falkordb_up():
    import falkordb
    db = falkordb.FalkorDB(host="localhost", port=6379)
    db.connection.ping()
    mods = db.connection.execute_command("MODULE", "LIST")
    ver = next(m[3] for m in mods if m[1] in (b"graph", "graph"))
    return f"FalkorDB module version {ver}"


def checkpointer():
    from langchain_falkordb.checkpoint import FalkorDBSaver
    FalkorDBSaver(host="localhost", port=6379, database="user_verify")
    import falkordb
    falkordb.FalkorDB(host="localhost", port=6379).select_graph("user_verify").delete()


def openai_key():
    assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY is empty"
    return "set (only needed for agent_live.py and 7_behavior_evals.py)"


check("Python 3.12+", lambda: (sys.version_info >= (3, 12)) or (_ for _ in ()).throw(RuntimeError(sys.version)), "install Python 3.12 (uv python install 3.12)")
check("pinned packages", pins, "run: uv sync")
check("FalkorDB on localhost:6379", falkordb_up, "run: docker run -d --name falkordb -p 6379:6379 -p 3000:3000 falkordb/falkordb:6.0.4")
check("FalkorDBSaver creates a user graph", checkpointer, "check the FalkorDB check above first")
check("OpenAI key", openai_key, "copy .env.example to .env and set OPENAI_API_KEY")
print("\nAll good. Start with steps/1_threads.py." if ok else "\nFix the FAIL lines, then run this again.")
sys.exit(0 if ok else 1)
