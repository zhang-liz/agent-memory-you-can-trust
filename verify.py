"""Check your setup and load the demo data. Prints OK, SKIP or FAIL with a fix for each check.

    docker compose up -d
    uv sync
    uv run verify.py
"""
import importlib.metadata as md
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent / "steps"))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(pathlib.Path(__file__).parent / ".env")
ok = True


class Skip(Exception):
    """Not needed for the setup check or the tests; needed for the live steps."""


def check(name, fn, fix):
    global ok
    try:
        detail = fn()
        print(f"OK    {name}" + (f" ({detail})" if detail else ""))
    except Skip as e:
        print(f"SKIP  {name}: {e}\n      for the live steps: {fix}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"FAIL  {name}: {type(e).__name__}: {str(e)[:200]}\n      fix: {fix}")


def pins():
    want = {"langchain": "1.4.9", "langgraph": "1.2.20", "langchain-falkordb": "0.2.0",
            "langchain-openai": "1.7.4", "falkordb": "1.8.1"}
    bad = {k: md.version(k) for k in want if md.version(k) != want[k]}
    assert not bad, f"unexpected versions {bad}"


def admin():
    from store import admin_db
    mods = admin_db().connection.execute_command("MODULE", "LIST")
    v = next(int(m[3]) for m in mods if m[1] in (b"graph", "graph"))
    return f"FalkorDB {v // 10000}.{v // 100 % 100}.{v % 100}"


def data():
    from store import CATALOG, admin_db, graph_name, load_catalog, reset_customer, store_json
    d = admin_db()
    if CATALOG not in d.list_graphs():
        load_catalog(d, store_json()["catalog"])
    for cid in (1, 2):  # Emma and Bob
        if graph_name(cid) not in d.list_graphs():
            reset_customer(cid, d)
    return "catalog, Emma and Bob loaded"


def reader():
    from store import CATALOG, graph_name, reader_db
    r = reader_db()
    name = r.select_graph(graph_name(1)).ro_query("MATCH (p:Person {me:true}) RETURN p.name").result_set
    r.select_graph(CATALOG).ro_query("MATCH (p:Product) RETURN count(p)")
    try:
        r.select_graph(graph_name(1)).query("CREATE (:X)")
        raise AssertionError("the read-only login could write")
    except Exception as e:  # noqa: BLE001
        if "could write" in str(e):
            raise
    return f"reads {name[0][0]}'s graph and the catalog; cannot write"


def model_key():
    assert os.getenv("MODEL"), "MODEL is empty"
    if not os.getenv("OPENAI_API_KEY"):
        raise Skip("OPENAI_API_KEY is empty; the setup check and the tests do not need it")
    return f"{os.environ['MODEL']}; only the live steps call it"


check("Python 3.12+", lambda: None if sys.version_info >= (3, 12) else (_ for _ in ()).throw(RuntimeError(sys.version)),
      "uv python install 3.12")
check("pinned packages", pins, "uv sync")
check("FalkorDB admin login", admin, "docker compose up -d (and check FALKORDB_* in .env match users.acl)")
check("demo data", data, "check the admin login above first")
check("read-only login", reader, "users.acl must hold the reader line with +info; then docker compose up -d --force-recreate")
check("model setting", model_key, "set MODEL and OPENAI_API_KEY in .env (see .env.example)")
print("\nAll good. Try: uv run --group notebook jupyter lab webinar.ipynb" if ok else "\nFix the FAIL lines, then run this again.")
sys.exit(0 if ok else 1)
