"""Step 4: unit checks for the memory tools and check_write. No model, no key.

    uv run python tests/test_tools.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "steps"))
from langchain_core.language_models import FakeListChatModel  # noqa: E402
from pydantic import ValidationError  # noqa: E402

import memory as M  # noqa: E402
from store import admin_db, graph_name, load_customer  # noqa: E402
from store_data import alice  # noqa: E402

TEST_ID = 999_999
db = admin_db()
name = graph_name(TEST_ID)
if name in db.list_graphs():
    db.select_graph(name).delete()
load_customer(db, {**alice(), "id": TEST_ID})
g = db.select_graph(name)
q = lambda s, p=None: g.query(s, p or {}).result_set  # noqa: E731
t = iter(range(M.now_ms(), M.now_ms() + 10**9, 1_000))  # strictly rising times, after the seed
chat_facts = lambda: q("MATCH ()-[r]->() WHERE r.src = 'chat' RETURN count(r)")[0][0]  # noqa: E731

try:
    # add, then same value = no change
    assert M.do_save_family(g, "Chloe", "sister", next(t)).startswith("added")
    assert M.do_save_family(g, "Chloe", "sister", next(t)).startswith("no change")
    assert q("MATCH (p:Person {name:'Chloe'}) RETURN count(p)") == [[1]], "one Chloe node (gift and family merged)"
    assert M.do_save_size(g, "Chloe", "S", next(t)).startswith("added")
    assert M.do_save_size(g, "Chloe", "S", next(t)).startswith("no change")
    # update: M -> S -> M gives one current edge and two ended ones
    assert M.do_save_size(g, "me", "M", next(t)).startswith("added")
    assert M.do_save_size(g, "me", "S", next(t)).startswith("updated")
    assert M.do_save_size(g, "me", "M", next(t)).startswith("updated")
    rows = q("MATCH (:Person {me:true})-[r:WEARS_SIZE]->(z) RETURN z.name, r.current, r.until IS NULL ORDER BY r.since")
    assert rows == [["M", False, False], ["S", False, False], ["M", True, True]], rows
    # delete = an end date, never a wipe
    assert M.do_like_style(g, "outdoor", next(t)).startswith("added")
    assert M.do_like_style(g, "outdoor", next(t)).startswith("no change")
    assert M.do_forget_style(g, "outdoor", next(t)).startswith("deleted")
    assert q("MATCH (:Person {me:true})-[r:LIKES]->() RETURN r.current, r.until IS NOT NULL") == [[False, True]]
    assert M.do_forget_style(g, "formal", next(t)).startswith("no change")
    # role change ends the old role
    assert M.do_save_family(g, "Noah", "cousin", next(t)).startswith("updated")
    assert q("MATCH (:Person {me:true})-[r:FAMILY]->(:Person {name:'Noah'}) RETURN r.role, r.current ORDER BY r.since") == [["friend", False], ["cousin", True]]
    # mark_gift: exactly one FOR edge; an item already marked is refused
    assert M.do_mark_gift(g, "denim jacket", "Chloe", next(t)).startswith("added")
    assert M.do_mark_gift(g, "denim jacket", "Chloe", next(t)).startswith("no change")
    assert M.do_mark_gift(g, "Denim Jacket", "Noah", next(t)).startswith("not saved")
    assert M.do_mark_gift(g, "ski boots", "Chloe", next(t)).startswith("not saved")
    # the reply comes from the database: a gift to an unknown person is "not saved", never "added"
    free = next(r[1] for r in M.find_items(g, "") if r[2] is None and r[1].lower() != "denim jacket")
    before = chat_facts()
    assert M.do_mark_gift(g, free, "Zed", next(t)).startswith("not saved")
    assert chat_facts() == before, "nothing written for an unknown person"
    assert q("MATCH (:Item {id:'i1'})-[f:FOR]->() RETURN count(f)") == [[1]]

    # check_write: quote, known person, name
    last = "My sister Chloe wears a small."
    assert M.check_write(g, last, "Chloe wears a small") is None
    assert M.check_write(g, last, "chloe WEARS a small!") is None, "case and punctuation ignored"
    assert "not in the customer's last message" in M.check_write(g, last, "Chloe wears a medium")
    assert "not a known person" in M.check_write(g, "Jessica wears a large", "Jessica wears a large", person="Jessica")
    assert "does not look like" in M.check_write(g, "my sister wears S", "my sister", new_name="my sister")
    assert M.check_write(g, last, "Chloe", new_name="Chloe") is None
    # the value must be in the quote (a real bad write from a live run, 2026-11-07:
    # "Chloe is a medium now" was saved as save_family("Chloe", "friend"))
    assert "does not say 'friend'" in M.check_write(g, "Chloe is a medium now.", "Chloe is a medium now", value="friend")
    assert M.check_write(g, "Chloe is a medium now.", "Chloe is a medium now", value="M") is None
    assert M.check_write(g, "My sister Chloe wears a small.", "My sister Chloe", value="sister") is None
    assert "does not say 'L'" in M.check_write(g, last, "Chloe wears a small", value="L")
    # a refused write saves nothing (same path as the tool)
    before = chat_facts()
    reason = M.check_write(g, "Jessica wears a large", "Jessica wears a large", person="Jessica")
    assert reason and chat_facts() == before

    # typed arguments: a bad value is a schema error, before any code runs
    w, r = M.make_tools(TEST_ID, FakeListChatModel(responses=["x"]))
    save_size = next(x for x in w if x.name == "save_size")
    like_style = next(x for x in w if x.name == "like_style")
    for tool_, args in [(save_size, {"person": "me", "size": "XXL", "quote": "x"}),
                        (like_style, {"style": "punk", "quote": "x"})]:
        try:
            tool_.args_schema.model_validate({**args, "runtime": None})
            raise AssertionError("bad value accepted")
        except ValidationError:
            pass
    # the agent never writes synced data
    assert q("MATCH ()-[r]->() WHERE r.src = 'sync' AND r.since IS NOT NULL RETURN count(r)") == [[0]]

    # ask_memory with a fake model: bad Cypher returns a string; an unknown person returns rows: []
    ro_graph = M.ReadOnlyFalkorDBGraph(name, host=M.HOST, port=M.PORT, **M.READER)
    from langchain_falkordb.chains import FalkorDBQAChain
    def qa(*responses):
        return FalkorDBQAChain.from_llm(FakeListChatModel(responses=list(responses)), graph=ro_graph,
                                        allow_dangerous_requests=True, return_intermediate_steps=True)
    out = M.do_ask_memory(qa("MATCH (n RETURN n"), "bad")
    assert out.startswith("query failed"), out
    out = M.do_ask_memory(qa("CREATE (:Person {name:'X'})"), "write")
    assert out.startswith("query failed"), "the read-only login refuses a write"
    out = M.do_ask_memory(qa("MATCH (:Person {me:true})-[:FAMILY {current:true}]->(p:Person {name:'Jessica'})-[:WEARS_SIZE {current:true}]->(z) RETURN z.name AS size",
                             "I don't know."), "What size does Jessica wear?")
    assert out.endswith("rows: []"), out
    print("OK: four choices, no change, end dates, roles, gifts, check_write, schema errors, ask_memory never raises")
finally:
    db.select_graph(name).delete()
