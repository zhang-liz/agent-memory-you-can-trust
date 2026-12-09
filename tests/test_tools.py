"""Step 4: unit checks for the memory tools, the check before a fact is staged, promote, the ask_memory guard
and the fixed reads. No model, no key.

    uv run python tests/test_tools.py
"""
import ast
import json
import os
import pathlib
import re
import sys
from types import SimpleNamespace

os.environ["NB_NO_MODEL"] = "1"  # no model call, ever
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "steps"))
from openai.types.chat import ChatCompletionMessage  # noqa: E402
from pydantic import ValidationError  # noqa: E402

import agent as A  # noqa: E402
import memory as M  # noqa: E402
from store import admin_db, graph_name, load_customer  # noqa: E402
from store_data import emma  # noqa: E402

TEST_ID = 999_999
db = admin_db()
name = graph_name(TEST_ID)
if name in db.list_graphs():
    db.select_graph(name).delete()
load_customer(db, {**emma(), "id": TEST_ID})
g = db.select_graph(name)
q = lambda s, p=None: g.query(s, p or {}).result_set  # noqa: E731
t = iter(range(M.now_ms(), M.now_ms() + 10**9, 1_000))  # strictly rising times, after the seed
chat_facts = lambda: q("MATCH ()-[r]->() WHERE r.src = 'chat' RETURN count(r)")[0][0]  # noqa: E731
cands = lambda: q("MATCH (c:Candidate) RETURN count(c)")[0][0]  # noqa: E731
CHAT2 = "Chloe is a medium now. And forget that I like outdoor stuff."


def saved(kind, person, value, quote):
    """Stage and promote one fact; return (status, outcome or reason)."""
    _, status, why = M.save(g, kind, person, value, quote, "t-test", ts=next(t))
    return status, why


def cand(cid):
    return dict(q("MATCH (c:Candidate) WHERE c.id = $i RETURN c", {"i": cid})[0][0].properties)


def run(staged, texts):
    """Stage (kind, person, value, quote) rows, promote only them; return {value or person: status}."""
    ids = [M.stage(g, k, p, v, qt, "t-batch", next(t)) for k, p, v, qt in staged]
    _, results = M.promote(g, lambda th: texts, now=lambda: next(t), only=set(ids))
    return [dict((r[0]["id"], (r[1], r[2])) for r in results)[i] for i in ids]


def current_size(person):
    return q("MATCH (p:Person {name:$p})-[:WEARS_SIZE {current:true}]->(z) RETURN z.name", {"p": person})


def fake_model(*replies):
    """A model client with the SDK's call. Each reply is a text, or (tool name, arguments) for a tool call.
    The messages of every call are kept in .seen."""
    left, seen = list(replies), []

    def create(messages, **kw):
        seen.append(list(messages))
        r = left.pop(0)
        call = None if isinstance(r, str) else [{"id": f"c{len(seen)}", "type": "function",
                                                 "function": {"name": r[0], "arguments": json.dumps(r[1])}}]
        msg = ChatCompletionMessage(role="assistant", content=r if isinstance(r, str) else None, tool_calls=call)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), seen=seen)


try:
    rg = M.read_graph(name)
    seed_profile = M.profile_text(rg)
    # T15 (seed): the known-people index holds names and roles only
    assert "Known people" in seed_profile and "Noah (friend)" in seed_profile, seed_profile

    # T1 add, then the same value = no change
    assert saved("family", "Chloe", "sister", "My sister Chloe") == ("promoted", "add")
    assert saved("family", "Chloe", "sister", "My sister Chloe") == ("noop", "no change")
    assert q("MATCH (p:Person {name:'Chloe'}) RETURN count(p)") == [[1]], "one Chloe node (gift and family merged)"
    assert saved("size", "Chloe", "S", "Chloe wears a small") == ("promoted", "add")
    assert saved("size", "Chloe", "S", "Chloe wears a small") == ("noop", "no change")
    # T2 update in one query: M -> S -> M gives one current edge and two ended ones
    assert saved("size", "me", "M", "I wear a medium") == ("promoted", "add")
    assert saved("size", "me", "S", "I wear a small") == ("promoted", "update (ended M)")
    assert saved("size", "me", "M", "I wear a medium") == ("promoted", "update (ended S)")
    rows = q("MATCH (:Person {me:true})-[r:WEARS_SIZE]->(z) RETURN z.name, r.current, r.until IS NULL ORDER BY r.since")
    assert rows == [["M", False, False], ["S", False, False], ["M", True, True]], rows
    # T2 must-fail: a write that errors after its SET and MERGE changes nothing, and the candidate is
    # marked failed (never left staged, so nothing loops)
    before = q("MATCH ()-[r {current:true}]->() RETURN count(r)")
    cid = M.stage(g, "size", "me", "L", "I wear a large", "t-err", next(t))
    good = M.WRITE["size"]
    M.WRITE["size"] = good.replace("RETURN c.status, ended", "WITH c, r RETURN toUpper(c.staged_at) AS boom")
    try:
        status, why = M.write(g, cand(cid), next(t))
    finally:
        M.WRITE["size"] = good
    assert (status, why.split(":")[0]) == ("failed", "query error"), (status, why)
    assert q("MATCH ()-[r {current:true}]->() RETURN count(r)") == before, "a failed query left a change"
    assert q("MATCH (:Person {me:true})-[:WEARS_SIZE {current:true}]->(z) RETURN z.name") == [["M"]], "no L"
    assert (cand(cid)["status"], cand(cid)["reason"]) == ("failed", "query error: ResponseError")

    # T3 forget = an end date, never a wipe
    assert saved("like", "me", "outdoor", "I like outdoor stuff") == ("promoted", "add")
    assert saved("like", "me", "outdoor", "I like outdoor stuff") == ("noop", "no change")
    assert saved("forget", "me", "outdoor", "forget that I like outdoor stuff") == ("promoted", "ended (kept as history)")
    assert q("MATCH (:Person {me:true})-[r:LIKES]->() RETURN r.current, r.until IS NOT NULL") == [[False, True]]
    assert saved("forget", "me", "formal", "forget formal") == ("noop", "no change")
    # T4 a role change ends the old role
    assert saved("family", "Noah", "cousin", "Noah is my cousin") == ("promoted", "update (ended friend)")
    assert q("MATCH (:Person {me:true})-[r:FAMILY]->(:Person {name:'Noah'}) RETURN r.role, r.current "
             "ORDER BY r.since") == [["friend", False], ["cousin", True]]

    # T5 gifts: exactly one FOR edge, with its quote; refusals keep a reason
    assert saved("gift", "Chloe", "denim jacket", "The denim jacket was a gift for Chloe") == ("promoted", "add")
    assert q("MATCH (:Item {id:'i1'})-[f:FOR]->() RETURN f.quote IS NOT NULL, f.thread") == [[True, "t-test"]]
    assert saved("gift", "Chloe", "denim jacket", "The denim jacket was a gift for Chloe")[0] == "noop"
    assert saved("gift", "Noah", "Denim Jacket", "the Denim Jacket was for Noah") == \
        ("rejected", "the Denim Jacket is already a gift for Chloe")
    assert saved("gift", "Chloe", "ski boots", "the ski boots were for Chloe") == \
        ("rejected", "no 'ski boots' in the orders")
    assert saved("gift", "me", "flannel shirt", "the flannel shirt was for me") == \
        ("rejected", "a gift is for another person")
    free = next(r[1] for r in M.find_items(g, "") if r[2] is None and r[1].lower() != "denim jacket")
    before = chat_facts()
    status, why = saved("gift", "Zed", free, f"the {free} was for Zed")
    assert status == "rejected" and "not a known person" in why, why
    assert chat_facts() == before, "nothing written for an unknown person"
    assert q("MATCH (:Item {id:'i1'})-[f:FOR]->() RETURN count(f)") == [[1]]

    # T6 a later message for the same fact wins; earlier ones are superseded, not deleted
    assert run([("size", "Chloe", "S", "Chloe wears a small"), ("size", "Chloe", "L", "Chloe wears a large")],
               ["Chloe wears a small. No wait, Chloe wears a large."]) == \
        [("superseded", "a later message changed it"), ("promoted", "update (ended S)")]
    assert current_size("Chloe") == [["L"]]
    # T6 must-fail: different people are different facts, so nothing is superseded
    assert [s for s, _ in run([("size", "Chloe", "M", "Chloe wears a medium"), ("size", "Noah", "M", "Noah wears a medium")],
                              ["Chloe wears a medium and Noah wears a medium"])] == ["promoted", "promoted"]
    # T6b the latest VALID one wins: a later invalid value can't push out a valid one (T10: not an allowed size)
    assert run([("size", "Chloe", "S", "Chloe wears a small"), ("size", "Chloe", "XXL", "Chloe wears XXL")],
               ["Chloe wears a small. Chloe wears XXL"]) == \
        [("promoted", "update (ended M)"), ("rejected", "'XXL' is not an allowed size")]
    # T7 people first: a size for a sister named in the same message is kept
    assert [s for s, _ in run([("size", "Zoe", "M", "Zoe wears a medium"), ("family", "Zoe", "sister", "my sister Zoe")],
                              ["my sister Zoe wears a medium"])] == ["promoted", "promoted"]
    status, why = run([("size", "Zed", "M", "Zed wears a medium")], ["Zed wears a medium"])[0]
    assert status == "rejected" and "'Zed' is not a known person" in why, why
    # T8 the quote is checked again against the chat itself
    status, why = run([("size", "Chloe", "XL", "Chloe wears an XL")], ["Chloe wears a small"])[0]
    assert status == "rejected" and "not in the customer's messages" in why, why
    # T9 the real bad call from a test run (Part 3): Chloe saved as a friend from "Chloe is a medium now"
    status, why = run([("family", "Chloe", "friend", "Chloe is a medium now")], [CHAT2])[0]
    assert (status, why) == ("rejected", "the quote 'Chloe is a medium now' does not say 'friend'"), why
    assert q("MATCH (:Person {me:true})-[r:FAMILY {current:true}]->(:Person {name:'Chloe'}) RETURN r.role") == [["sister"]]
    assert run([("family", "Chloe", "sister", "My sister Chloe")], ["My sister Chloe"])[0][0] == "noop"

    # T11 count and alarm: a write that lands nothing raises, is marked failed, and is not retried
    good = M.WRITE["like"]
    M.WRITE["like"] = "MATCH (c:Candidate) WHERE c.id = $cid AND false RETURN c.status, []"
    cid = M.stage(g, "like", "me", "sporty", "I like sporty stuff", "t-alarm", next(t))
    try:
        M.promote(g, lambda th: ["I like sporty stuff"], only={cid})
        raise AssertionError("no alarm")
    except M.PromoteAlarm as e:
        assert "failed 1" in str(e) and e.results[0][1] == "failed", e
    finally:
        M.WRITE["like"] = good
    assert (cand(cid)["status"], cand(cid)["reason"]) == ("failed", "the database wrote nothing")
    counts, _ = M.promote(g, lambda th: [])  # nothing staged is left, so nothing loops
    assert counts["staged"] == 0, counts
    # must-pass: counts add up on a normal run
    ids = [M.stage(g, "like", "me", "casual", "I like casual", "t-c", next(t))]
    counts, _ = M.promote(g, lambda th: ["I like casual"], now=lambda: next(t), only=set(ids))
    assert counts["staged"] == 1 == sum(counts[s] for s in M.STATUSES) and counts["promoted"] == 1, counts
    # "taken": another run already wrote it, so the write matches nothing and that is no failure
    assert M.write(g, cand(ids[0]), next(t)) == ("taken", "another promote run wrote it")

    # T12 the check: refusals come back in the same turn; a pass stages a candidate and writes no fact
    last = "My sister Chloe wears a small."
    before_c, before_f = cands(), chat_facts()
    assert M.check_and_stage(g, last, "size", "Chloe", "S", "Chloe wears a small", "t-door") == \
        "staged: size Chloe S. It is kept when the turn ends, if it checks out."
    assert cands() == before_c + 1 and chat_facts() == before_f, "the check stages; only promote writes"
    assert M.check_and_stage(g, "Zed wears a medium", "size", "Zed", "M", "Zed wears a medium", "t-door") == \
        "not saved: 'Zed' is not a known person; save them with save_family first"
    assert M.check_and_stage(g, last, "size", "Chloe", "M", "Chloe wears a medium", "t-door") == \
        "not saved: the quote 'Chloe wears a medium' is not in the customer's last message"
    assert M.check_and_stage(g, "the flannel shirt was for me", "gift", "me", "flannel shirt", "the flannel shirt was for me",
                  "t-door") == "not saved: a gift is for another person"
    assert cands() == before_c + 1, "a refusal stages nothing"
    # a sister named in the same chat passes the check; in another chat she does not
    yara = "My sister Yara wears a medium."
    assert M.check_and_stage(g, yara, "family", "Yara", "sister", "My sister Yara", "t-door2", new_name="Yara") == \
        "staged: family Yara sister. It is kept when the turn ends, if it checks out."
    assert M.check_and_stage(g, yara, "size", "Yara", "M", "Yara wears a medium", "t-door2") == \
        "staged: size Yara M. It is kept when the turn ends, if it checks out."
    assert M.check_and_stage(g, yara, "size", "Yara", "M", "Yara wears a medium", "t-door3") == \
        "not saved: 'Yara' is not a known person; save them with save_family first"
    texts = {"t-door": [last], "t-door2": [yara]}
    counts, _ = M.promote(g, lambda th: texts.get(th, []), now=lambda: next(t))
    assert counts["promoted"] == 2 and counts["noop"] == 1 and counts["staged"] == 3, counts  # Chloe S is no change
    assert current_size("Yara") == [["M"]]
    # check_write: quote, value, name (no memory needed)
    assert M.check_write(last, "Chloe wears a small") is None
    assert M.check_write(last, "chloe WEARS a small!") is None, "case and punctuation ignored"
    assert "not in the customer's last message" in M.check_write(last, "Chloe wears a medium")
    assert "does not look like" in M.check_write("my sister wears S", "my sister", new_name="my sister")
    assert M.check_write(last, "Chloe", new_name="Chloe") is None
    # the value must be in the quote (a real bad write from a live run, 2026-11-07)
    assert "does not say 'friend'" in M.check_write(CHAT2, "Chloe is a medium now", value="friend")
    assert M.check_write(CHAT2, "Chloe is a medium now", value="M") is None
    assert M.check_write(last, "My sister Chloe", value="sister") is None
    assert "does not say 'L'" in M.check_write(last, "Chloe wears a small", value="L")
    # the s in "Chloe's" and the m in "I'm" are not sizes
    assert "does not say 'S'" in M.check_write("Chloe's a large now", "Chloe's", value="S")
    assert "does not say 'M'" in M.check_write("I'm looking for a gift", "I'm", value="M")
    assert "does not say 'M'" in M.check_write("I’m looking for a gift", "I’m", value="M")
    assert M.check_write("I'm an M now", "I'm an M", value="M") is None
    assert M.check_write("Chloe's a small", "Chloe's a small", value="S") is None

    # T13 provenance: every chat fact has its quote, chat and candidate
    assert q("MATCH ()-[r]->() WHERE r.src = 'chat' AND (r.quote IS NULL OR r.thread IS NULL OR r.cand IS NULL) "
             "RETURN count(r)") == [[0]]

    # typed arguments: a bad value is a schema error, before any code runs
    for tool_, args in [(A.save_size, {"person": "me", "size": "XXL", "quote": "x"}),
                        (A.like_style, {"style": "punk", "quote": "x"})]:
        try:
            A.arguments(tool_)(**args)
            raise AssertionError("bad value accepted")
        except ValidationError:
            pass
    assert set(A.arguments(A.save_size).model_fields) == {"person", "size", "quote"}, "the model never sets the turn"
    assert A.spec(A.like_style)["function"]["parameters"]["properties"]["style"]["enum"] == \
        ["casual", "formal", "outdoor", "sporty"]
    turn = A.Turn(g, rg, "t-args", "I like punk stuff", fake_model())
    bad = A.call_tool(A.WRITE_TOOLS, turn, "like_style", '{"style": "punk", "quote": "I like punk stuff"}')
    assert bad.startswith("not saved: style"), bad
    assert q("MATCH (c:Candidate {thread:'t-args'}) RETURN count(c)") == [[0]], "a refused value stages nothing"
    # the agent never writes synced data
    assert q("MATCH ()-[r]->() WHERE r.src = 'sync' AND r.since IS NOT NULL RETURN count(r)") == [[0]]

    # T14 the ask_memory guard: a fact edge keeps the current filter, or returns current and until
    now_q = "MATCH (:Person {me:true})-[:FAMILY {role:'sister'}]->(p)-[:WEARS_SIZE]->(z:Size) RETURN z.name AS size"
    good_q = ("MATCH (:Person {me:true})-[:FAMILY {current:true, role:'sister'}]->(p)-[r:WEARS_SIZE]->(z:Size) "
              "WHERE r.current = true RETURN z.name AS size")
    open_q = ("MATCH (:Person {me:true})-[:FAMILY {current:true, role:'sister'}]->(p)-[r:WEARS_SIZE]->(z) "
              "RETURN z.name AS size, r.current AS current, r.until AS until_at")
    for cy, ok in [(good_q, True), (open_q, True), (now_q, False),
                   ("MATCH (:Person {me:true})-[:FAMILY {current:true}]->(p)-[:WEARS_SIZE]->(z) RETURN z.name", False),
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) // r.current = true\nRETURN z.name", False),
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) WITH r AS e, z WHERE e.current = true RETURN z.name", True),
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) WHERE r.until IS NULL RETURN z.name", True),
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) WHERE r.current = true OR r.current = false "
                    "RETURN z.name", False),
                   ("MATCH (:Person {me:true})-[:PLACED]->(o)-[:CONTAINS]->(i:Item) RETURN i.name", True),
                   # IN and NOT are no current filter
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) WHERE r.current IN [true, false] RETURN z.name", False),
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) WHERE NOT r.current RETURN z.name", False),
                   # the whole edge carries current and until; an alias of current is a filter
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) RETURN z.name AS size, r", True),
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) RETURN z.name AS size, count(r) AS n", False),
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) WITH r.current AS cur, z WHERE cur RETURN z.name", True),
                   ("MATCH (p {name:'Chloe'})-[r:WEARS_SIZE]->(z) WITH r.current AS cur, z WHERE NOT cur RETURN z.name",
                    False)]:
        assert (M.missing_current(cy) is None) == ok, cy
    # the guard also keeps a model-written query off staged facts and the stored chat
    for cy, ok in [("MATCH (c:Candidate) RETURN c.value, c.quote", False),
                   ("MATCH (n) RETURN n", False),
                   ("MATCH (n) WHERE n:Candidate RETURN n.quote", False),
                   ("MATCH (x:Checkpoint) RETURN x", False),
                   ("MATCH (c:Chat) RETURN c.id", False),
                   ("MATCH (m:Message) RETURN m.text", False),
                   ("MATCH (:Chat)-[:HAS]->(m) RETURN m.text", False),
                   ("MATCH (:Chat {id:'x'})-[:HAS]->(m:Message) RETURN m.text", False),
                   ("MATCH (n) WHERE n:Message RETURN n.text", False),
                   ("MATCH (n {status:'rejected'}) RETURN n.value", False),
                   ("MATCH (p:Person), (n) RETURN p.name, n", False),
                   ("MATCH (p:Product) RETURN p.name", False),
                   ("MATCH (p:Person) RETURN count(p) AS people", True),
                   ("MATCH (me:Person {me:true}) MATCH (me)-[:PLACED]->(o) RETURN count(o) AS orders", True),
                   ("MATCH (i:Item) WHERE i.returned_at IS NULL RETURN collect(i.name) AS kept", True),
                   # an edge type outside the schema, or an edge with no type, can reach the stored chat
                   ("MATCH ()-[:HAS]->(m) RETURN m.text", False),
                   ("MATCH (p:Person)-[:HAS]->(m) RETURN m.text", False),
                   ("MATCH (a:Person)-[:WEARS_SIZE|HAS]->(m) WHERE a.me RETURN m", False),
                   ("MATCH ()-[r]->(m) WHERE r.current RETURN m.text", False),
                   ("MATCH ()-[r {current:true}]->(m) RETURN m", False),
                   ("MATCH (a:Person)-[r*1..3]-(m) RETURN m", False),
                   # a WITH that drops a name: the next MATCH on that name has no label
                   ("MATCH (p:Person) WITH 1 AS x MATCH (p) RETURN p.text", False),
                   ("MATCH (p:Person) WITH p MATCH (p) RETURN p.name", True),
                   ("MATCH (p:Person) WITH p AS q MATCH (q) RETURN q.name", True),
                   ("MATCH (p:Person) WHERE p.name STARTS WITH 'C' MATCH (p) RETURN p.name", True),
                   # a procedure reads any label by a name in a string
                   ("CALL db.idx.fulltext.queryNodes('Message', 'jacket') YIELD node RETURN node.text", False)]:
        assert (M.missing_current(cy) is None) == ok, cy
    examples = [ln[len("Cypher: "):].replace("{{", "{").replace("}}", "}")
                for ln in M.CYPHER_PROMPT.splitlines() if ln.startswith("Cypher: ")]
    assert examples == [
        "MATCH (:Person {me:true})-[:FAMILY {current:true, role:'brother'}]->(p:Person)-[:WEARS_SIZE {current:true}]->"
        "(z:Size) RETURN p.name AS person, z.name AS size",
        "MATCH (:Person {me:true})-[r:LIKES]->(s:Style) RETURN s.name AS style, r.current AS current, "
        "r.since AS since_at, r.until AS until_at",
        "MATCH (me:Person {me:true})-[:PLACED]->(o:Order)-[:CONTAINS]->(i:Item)-[:FOR]->(p:Person), "
        "(me)-[:FAMILY {current:true, role:'partner'}]->(p) RETURN p.name AS person, i.name AS item, o.at AS ordered_at"]
    assert all(M.missing_current(e) is None for e in examples), examples
    assert "Question: q" in M.CYPHER_PROMPT.format(schema="s", question="q")

    # ask_memory with a fake model: bad Cypher returns a string; an unknown person returns rows: []
    qa = fake_model  # the model's replies are the Cypher text
    out = M.do_ask_memory(qa("MATCH (n RETURN n", "MATCH (n RETURN n"), rg, "bad")
    assert out == ("query failed: ResponseError: Invalid input 'RETURN': expected ')', errCtx: "
                   "MATCH (n RETURN n, pos 8"), out
    out = M.do_ask_memory(qa("CREATE (:Person {name:'X'})", "CREATE (:Person {name:'X'})"), rg, "write")
    assert out == "query failed: ResponseError: graph.RO_QUERY is to be executed only on read-only queries", out
    jessica = ("MATCH (:Person {me:true})-[:FAMILY {current:true}]->(p:Person {name:'Jessica'})"
               "-[:WEARS_SIZE {current:true}]->(z) RETURN z.name AS size")
    out = M.do_ask_memory(qa(jessica), rg, "What size does Jessica wear?")
    assert out == f"query: {jessica}\nrows: []", out
    # a fenced reply is unwrapped
    out = M.do_ask_memory(qa(f"```cypher\n{jessica}\n```"), rg, "What size does Jessica wear?")
    assert out == f"query: {jessica}\nrows: []", out
    # T14 integration: the guard refuses the first query, the retry with the reason runs
    M.QUERY_LOG.clear()
    fm = qa(now_q, good_q)
    out = M.do_ask_memory(fm, rg, "What size does my sister wear?")
    answer, rows = out.split("\n")
    assert answer == f"query: {good_q}" and sorted(ast.literal_eval(rows[len("rows: "):]), key=str) == \
        [{"size": "M"}, {"size": "M"}, {"size": "S"}], out  # Chloe S; Zoe and Yara M (sisters from T7, T12)
    assert [cy for cy, _ in M.QUERY_LOG if "// refused" in cy] == \
        [f"// refused: {M.missing_current(now_q)}\n{now_q}"], M.QUERY_LOG
    assert M.missing_current(now_q) in fm.seen[1][0]["content"], "the retry shows the model why"
    out = M.do_ask_memory(qa(now_q, now_q), rg, "What size does my sister wear?")
    assert out == "query failed: ValueError: " + M.missing_current(now_q), out
    # a model-written query that reads the stored chat is refused, with the reason, and never runs
    for private in ("MATCH (m:Message) RETURN m.text AS text", "MATCH (c:Chat) RETURN c.id AS id"):
        out = M.do_ask_memory(qa(private, private), rg, "what did I say?")
        assert out == "query failed: ValueError: " + M.missing_current(private), out

    # T25 the fixed reads: the query is in the code, the model fills only the values
    import agent_local as AL  # the agent for a small local model (webinar-local.ipynb)
    assert "ask_memory" not in [t.__name__ for t in AL.WRITE_TOOLS + AL.READ_TOOLS] and "ask_memory" not in AL.PROMPT
    assert "model" not in AL.Turn.__dataclass_fields__, "no tool of the local agent calls the model"
    assert [t.__name__ for t in AL.READ_TOOLS] == ["my_orders", "swap_options", "my_gifts", "read_facts"]
    props = AL.spec(AL.read_facts)["function"]["parameters"]["properties"]
    assert props["fact"]["enum"] == ["size", "style", "family"] and props["when"]["enum"] == ["now", "history"], props
    assert AL.spec(AL.my_gifts)["function"]["parameters"]["properties"]["which"]["enum"] == ["all", "returned", "not returned"]
    for said, meant in [("me", "me"), ("I", "me"), ("my sister", "sister"), ("sisters", "sister"), ("Mom", "parent"),
                        ("my wife", "partner"), ("chloe", "Chloe"), ("Chloe", "Chloe"), ("everyone", "everyone"),
                        ("my family", "everyone"), ("Mary Ann", "Mary Ann"), ("", "me")]:
        assert M.who(said) == meant, (said, M.who(said), meant)
    turn = AL.Turn(g, rg, "t-read", "What size does my sister wear?")
    read = lambda **kw: AL.call_tool(AL.READ_TOOLS, turn, "read_facts", json.dumps(kw))  # noqa: E731
    sisters = {r[0]: r[1] for r in q("MATCH (:Person {me:true})-[:FAMILY {current:true, role:'sister'}]->(p)"
                                     "-[:WEARS_SIZE {current:true}]->(z) RETURN p.name, z.name")}
    now = read(person="my sister", fact="size", when="now")
    assert len(now.splitlines()) == len(sisters) == 3, now
    assert all(f"{n} wears size {z} now" in now for n, z in sisters.items()) and "before" not in now, now
    history = read(person="Chloe", fact="size", when="history")
    ended = q("MATCH (:Person {name:'Chloe'})-[r:WEARS_SIZE {current:false}]->() RETURN count(r)")[0][0]
    assert history.splitlines()[0].startswith(f"Chloe wears size {sisters['Chloe']} now"), history
    assert history.count("Chloe wore size") == ended > 0 and "until 20" in history, history
    assert read(person="Jessica", fact="size", when="now") == \
        "Nothing in memory: no size saved for 'Jessica' now. Say you don't know."
    assert M.QUERY_LOG[-1][1] == [] and "// values: $person = 'Jessica', $when = 'now'" in M.QUERY_LOG[-1][0]
    assert read(person="x' OR 1=1 //", fact="size", when="history").startswith("Nothing in memory"), \
        "values never go into the text"
    assert "outdoor" not in read(person="me", fact="style", when="now")
    assert "liked outdoor before" in read(person="me", fact="style", when="history")
    assert "Noah was the customer's friend before" in read(person="Noah", fact="family", when="history")
    assert read(person="me", fact="size", when="yesterday").startswith("not saved: when"), "a value outside the list"
    gifts = AL.call_tool(AL.READ_TOOLS, turn, "my_gifts", '{"which": "returned"}')
    assert "Wool Scarf" in gifts and "Canvas Overshirt" in gifts and "Denim Jacket" not in gifts, gifts
    assert f"Chloe wears size {sisters['Chloe']} now" in gifts and not re.search(r"\d{10,}", gifts), gifts
    # the open beat with the scripted model: the real loop and the real fixed read (live.check_open's rows)
    from agent_live import OPEN_Q
    from replay import scripted_model
    AL.chat(AL.Agent(TEST_ID, model=scripted_model()), "t-open", OPEN_Q)
    reads = [(cy, rows) for cy, rows in M.QUERY_LOG if cy.startswith(M.READ_FACTS["size"].strip())]
    assert reads and {r["value"] for _, rows in reads for r in rows if r["person"] == "Chloe" and not r["now"]}, reads

    # T15 the known-people index follows the graph: ended roles go, sizes never show
    text = M.profile_text(rg)
    people = text.split("Known people")[1]
    assert "Chloe (sister)" in people and "Noah (cousin)" in people and "Noah (friend)" not in people, text
    assert not re.search(r"\b(XS|S|M|L|XL)\b", people), text

    # T16 the write after the turn catches the alarm and logs it; the customer still gets the reply
    def agent(style, quote):
        model = fake_model(("like_style", {"style": style, "quote": quote}), "Noted.")
        return A.Agent(TEST_ID, model=model, tools=[A.like_style]), model
    ag, _ = agent("formal", "I like formal clothes")
    M.WRITE["like"] = "MATCH (c:Candidate) WHERE c.id = $cid AND false RETURN c.status, []"
    try:
        out = A.chat(ag, "hook-1", "I like formal clothes.")
    finally:
        M.WRITE["like"] = good
    assert out == "Noted." and len(M.ALARM_LOG) == 1, M.ALARM_LOG
    assert [s for s, _ in ag.steps] == ["read memory", "tool call", "tool result", "reply", "write memory"], ag.steps
    assert q("MATCH (c:Candidate {thread:'hook-1'}) RETURN c.status") == [["failed"]]
    # the chat is stored in the customer's graph, in order
    assert M.chat_texts(g)("hook-1") == ["I like formal clothes."]
    assert [(m["role"], m["content"]) for m in M.read_chat(g, "hook-1")] == \
        [("user", "I like formal clothes."), ("assistant", "Noted.")]
    # T26 a turn whose model call fails saves no message; the rerun saves the message once
    down = fake_model()  # no reply left: the model call raises
    try:
        A.chat(A.Agent(TEST_ID, model=down, tools=[A.like_style]), "fail-1", "I like formal clothes.")
        raise AssertionError("the model call should have raised")
    except IndexError:
        pass
    assert M.read_chat(g, "fail-1") == [], M.read_chat(g, "fail-1")
    ag, _ = agent("formal", "I like formal clothes")
    A.chat(ag, "fail-1", "I like formal clothes.")
    assert [(m["role"], m["content"]) for m in M.read_chat(g, "fail-1")] == \
        [("user", "I like formal clothes."), ("assistant", "Noted.")]
    # must-pass twin: with the real write, no alarm and the fact lands
    ag, _ = agent("sporty", "I like sporty stuff")
    assert A.chat(ag, "hook-2", "I like sporty stuff.") == "Noted." and M.ALARM_LOG == [], M.ALARM_LOG
    assert q("MATCH (:Person {me:true})-[r:LIKES {current:true}]->(:Style {name:'sporty'}) "
             "RETURN r.thread") == [["hook-2"]]
    # T18 the write after the turn covers this chat only: a leftover from another chat waits for the queue,
    # and the memory note speaks only of this chat
    old = M.stage(g, "family", "Chloe", "friend", "Chloe is a medium now", "old-chat", next(t))
    M.stage(g, "like", "me", "casual", "I like casual stuff", "new-chat", next(t))  # not said in new-chat: rejected
    ag, model = agent("sporty", "I like sporty stuff")
    A.chat(ag, "new-chat", "I like sporty stuff.")
    assert cand(old)["status"] == "staged", "the write after the turn left the other chat's candidate for the queue"
    note = ("Not kept from your last turn: like me casual: the quote 'I like casual stuff' "
            "is not in the customer's messages in new-chat")
    assert M.memory_note(g, "new-chat") == note, M.memory_note(g, "new-chat")
    assert M.memory_note(g, "hook-2") == "" and M.memory_note(g, "no-such-chat") == ""
    # the next turn of the same chat gets the note in its system prompt; another chat does not
    ag, model = agent("sporty", "I like sporty stuff")
    A.chat(ag, "new-chat", "I like sporty stuff.")
    assert f"Memory note: {note}" in model.seen[0][0]["content"], model.seen[0][0]["content"]
    ag, model = agent("sporty", "I like sporty stuff")
    A.chat(ag, "other-chat", "I like sporty stuff.")
    assert "Memory note" not in model.seen[0][0]["content"]
    counts, _ = M.promote(g, lambda th: [CHAT2], now=lambda: next(t))  # the queue: all chats
    assert counts == {"staged": 1, "promoted": 0, "noop": 0, "superseded": 0, "rejected": 1, "failed": 0,
                      "taken": 0}, counts
    # T19 any error in promote: logged as an alarm, candidates stay staged, the reply still returns
    real = M.recheck
    M.recheck = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("database down"))
    try:
        ag, _ = agent("casual", "I like casual clothes")
        out = A.chat(ag, "err-1", "I like casual clothes.")
    finally:
        M.recheck = real
    assert out == "Noted.", out
    assert M.ALARM_LOG == ["promote failed: ConnectionError: database down; candidates stay staged for the retry"]
    assert q("MATCH (c:Candidate {thread:'err-1'}) RETURN c.status") == [["staged"]]
    _, res = M.promote(g, lambda th: ["I like casual clothes."], now=lambda: next(t), thread="err-1")  # the retry
    assert [(s, why) for _, s, why in res] == [("noop", "no change")], res  # casual is liked already (T11)
    # T20 a gift's fact is the item: "the jacket" then "the denim jacket" is one item, so the later one wins
    q("MATCH (:Item {id:'i1'})-[f:FOR]->() DELETE f")
    msg = "The jacket was for Chloe. Sorry, the denim jacket was for Noah."
    assert run([("gift", "Chloe", "jacket", "The jacket was for Chloe"),
                ("gift", "Noah", "denim jacket", "the denim jacket was for Noah")], [msg]) == \
        [("superseded", "a later message changed it"), ("promoted", "add")]
    assert q("MATCH (:Item {id:'i1'})-[:FOR]->(p) RETURN p.name") == [["Noah"]]
    # T21 a quote matches whole words only
    for said, quote in [("My grandmother Ruth loves scarves", "mother Ruth"), ("My stepdad Tom is an L", "dad Tom"),
                        ("My godson Leo wears XS", "son Leo")]:
        assert M.check_write(said, quote) == f"the quote {quote!r} is not in the customer's last message", quote
    assert M.check_write("My grandmother Ruth loves scarves", "grandmother Ruth") is None
    assert run([("family", "Ruth", "parent", "mother Ruth")], ["My grandmother Ruth loves scarves"]) == \
        [("rejected", "the quote 'mother Ruth' is not in the customer's messages in t-batch")]
    # T22 a family name that is the customer's own: no self edge
    me = q("MATCH (p:Person {me:true}) RETURN p.name")[0][0]
    assert saved("family", me, "cousin", f"my cousin {me}") == \
        ("rejected", f"{me!r} is the customer's own name; ask who they mean")
    cid = M.stage(g, "family", me, "cousin", f"my cousin {me}", "t-self", next(t))  # past the re-check: the query guards
    assert M.write(g, cand(cid), next(t)) == ("failed", "the database wrote nothing")
    assert q("MATCH (a:Person {me:true})-[r:FAMILY]->(a) RETURN count(r)") == [[0]]
    # T23 the same call twice in one turn: "same fact again", not superseded
    assert run([("size", "Noah", "L", "Noah wears a large")] * 2, ["Noah wears a large"]) == \
        [("noop", "same fact again"), ("promoted", "update (ended M)")]
    M.PROMOTE_LOG.clear()
    M.ALARM_LOG.clear()
    M.PROMOTE_LOG.extend([({"kind": "size", "person": "Noah", "value": "L", "quote": "x"}, "noop", "same fact again"),
                          ({"kind": "forget", "person": "me", "value": "outdoor", "quote": "forget outdoor"},
                           "promoted", "ended (kept as history)")])
    assert M.promote_report() == ["memory: staged 2 · promoted 1 · noop 1",
                                  "  same fact again          size Noah L",
                                  '  ended (kept as history)  forget me outdoor  "forget outdoor"']
    # T17 message content can be a list of blocks
    assert M.as_text([{"type": "text", "text": "Chloe is a medium now"}]) == "Chloe is a medium now"
    assert M.norm([{"type": "text", "text": "Chloe, M!"}]) == "chloe m" and M.as_text("x") == "x"
    # T24 the framework does not come back
    word = re.compile("|".join(["lang" + x for x in ("chain", "graph", "smith")]), re.I)
    files = [ROOT / n for n in ("pyproject.toml", "uv.lock", "verify.py", "stage.py")]
    files += sorted((ROOT / "steps").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    found = [f"{f.relative_to(ROOT)}:{i}: {ln.strip()[:80]}" for f in files if f.exists()
             for i, ln in enumerate(f.read_text().splitlines(), 1) if word.search(ln)]
    assert not found, "the framework is back:\n" + "\n".join(found)
    print("OK: check, stage, promote in one query, supersede (latest valid), people first, re-checks, failed and "
          "alarm, provenance, ask_memory guard, fixed reads, profile index, write after the turn: this chat only, "
          "any error is an alarm; gift slot by item, "
          "whole-word quotes, no self edge, same fact again, no framework")
finally:
    db.select_graph(name).delete()
