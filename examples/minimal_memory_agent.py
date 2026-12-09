"""A memory agent in one file: the four steps of part 8 of webinar.ipynb, with the same queries.

    uv run python examples/minimal_memory_agent.py "I wear a medium, and I like outdoor stuff."

1. One graph per user, from the login.  2. Typed write tools that stage.
3. Read before the turn, write after it.  4. A read-only login for every read.
Only two libraries: openai and falkordb. With no OPENAI_API_KEY it runs the same path with no model: the
tool calls a model would make for the message above. Settings: FALKORDB_HOST, FALKORDB_PORT, the passwords.
"""
import json
import os
import sys
import time
import uuid

from falkordb import FalkorDB

HOST, PORT = os.getenv("FALKORDB_HOST", "localhost"), int(os.getenv("FALKORDB_PORT", "6379"))
ADMIN = {"username": "default", "password": os.getenv("FALKORDB_ADMIN_PASSWORD", "admin-local-only")}
READER = {"username": "reader", "password": os.getenv("FALKORDB_READER_PASSWORD", "reader-local-only")}
SIZES, STYLES = ["XS", "S", "M", "L", "XL"], ["casual", "formal", "outdoor", "sporty"]

STAGE = """CREATE (:Candidate {id:$id, kind:$kind, person:$person, value:$value, quote:$quote,
               thread:$thread, status:'staged', staged_at:$ts})"""
PERSON = "MATCH (p:Person) WHERE ($person = 'me' AND p.me = true) OR (p.name = $person AND p.me IS NULL)"
WRITE = {"size": """MATCH (c:Candidate {id:$cid, status:'staged'})
        """ + PERSON + """
        OPTIONAL MATCH (p)-[old:WEARS_SIZE {current:true}]->(z:Size) WHERE z.name <> $value
        SET old.current = false, old.until = $ts
        WITH c, p, collect(z.name) AS ended
        MERGE (n:Size {name:$value})
        MERGE (p)-[r:WEARS_SIZE {current:true}]->(n)
        ON CREATE SET r.since = $ts, r.src = 'chat', r.quote = $quote, r.thread = $thread, r.cand = $cid
        SET c.status = CASE WHEN r.cand = $cid THEN 'promoted' ELSE 'noop' END, c.done_at = $ts
        RETURN c.status, ended""",
         "like": """MATCH (c:Candidate {id:$cid, status:'staged'}) MATCH (me:Person {me:true})
        MERGE (s:Style {name:$value})
        MERGE (me)-[r:LIKES {current:true}]->(s)
        ON CREATE SET r.since = $ts, r.src = 'chat', r.quote = $quote, r.thread = $thread, r.cand = $cid
        SET c.status = CASE WHEN r.cand = $cid THEN 'promoted' ELSE 'noop' END, c.done_at = $ts
        RETURN c.status, []"""}
PROFILE = """MATCH (me:Person {me:true})
             OPTIONAL MATCH (me)-[:WEARS_SIZE {current:true}]->(z:Size)
             OPTIONAL MATCH (me)-[f:FAMILY {current:true}]->(p:Person)
             RETURN me.name, z.name, collect(p.name + ' (' + f.role + ')')"""
SAVE_MESSAGE = """MERGE (c:Chat {id:$chat})
                  WITH c OPTIONAL MATCH (c)-[:HAS]->(m:Message)
                  WITH c, count(m) AS n
                  CREATE (c)-[:HAS]->(:Message {n:n, role:$role, text:$text, at:$ts})"""
READ_CHAT = """MATCH (:Chat {id:$chat})-[:HAS]->(m:Message)
               RETURN m.role, m.text ORDER BY m.n"""


def now_ms():
    return int(time.time() * 1000)


def graphs(user_id):
    """Step 1: the login gives the user id; the app turns it into one graph name. The model never sees it."""
    name = f"user_c{int(user_id)}"
    graph = FalkorDB(host=HOST, port=PORT, **ADMIN).select_graph(name)
    graph.query("MERGE (me:Person {me:true}) ON CREATE SET me.name = 'Customer'")   # a new user: one node
    return graph, FalkorDB(host=HOST, port=PORT, **READER).select_graph(name)   # step 4: reads use this login


def said(quote, message):                      # the quote is in her own words
    return " ".join(quote.lower().split()) in " ".join(message.lower().split())


def stage(turn, kind, person, value, quote):
    """Step 2: a write tool checks the quote, then stages a candidate. No fact is written here."""
    if not quote or not said(quote, turn["message"]):
        return f"not saved: the quote {quote!r} is not in the customer's message"
    turn["graph"].query(STAGE, {"id": uuid.uuid4().hex[:12], "kind": kind, "person": person, "value": value,
                                "quote": quote, "thread": turn["chat"], "ts": now_ms()})
    return f"staged: {kind} {person} {value}"


TOOLS = {  # the types are the rules: the model can pass only these values
    "save_size": ({"person": {"type": "string"}, "size": {"enum": SIZES}, "quote": {"type": "string"}},
                  "Save the size a person wears now. person: 'me' or a first name. quote: their exact words.",
                  lambda turn, person, size, quote: stage(turn, "size", person, size, quote)),
    "like_style": ({"style": {"enum": STYLES}, "quote": {"type": "string"}},
                   "Save a style the customer likes in general. quote: their exact words.",
                   lambda turn, style, quote: stage(turn, "like", "me", style, quote)),
}
SPECS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": p, "required": list(p)}}} for n, (p, d, _) in TOOLS.items()]


def call_tool(turn, name, json_args):
    props, _, run, args = *TOOLS[name], json.loads(json_args)
    bad = [k for k, rule in props.items() if "enum" in rule and args.get(k) not in rule["enum"]]
    return f"not saved: {bad[0]} must be one of {props[bad[0]]['enum']}" if bad else run(turn, **args)


def write_after_turn(graph, chat):
    """Step 3, after the turn: each staged fact of this chat, checked again, then written in one query."""
    texts = [t for r, t in graph.ro_query(READ_CHAT, {"chat": chat}).result_set if r == "user"]
    rows = graph.ro_query("MATCH (c:Candidate {status:'staged', thread:$t}) RETURN c.id, c.kind, c.person, "
                          "c.value, c.quote ORDER BY c.staged_at", {"t": chat}).result_set
    done = []
    for cid, kind, person, value, quote in rows:
        if any(said(quote, t) for t in texts):
            status = graph.query(WRITE[kind], {"cid": cid, "person": person, "value": value, "quote": quote,
                                               "thread": chat, "ts": now_ms()}).result_set[0][0]
            done.append(f"{status}: {kind} {person} {value}")
    return done


def run_turn(user_id, chat, message, model=None, scripted=()):
    graph, reader = graphs(user_id)
    name, size, people = reader.ro_query(PROFILE).result_set[0]          # step 3, before: read memory
    memory = f"From memory: customer {name}, own size {size or 'unknown'}, people {', '.join(people) or 'none'}."
    print(memory)
    turn = {"graph": graph, "chat": chat, "message": message}
    history = [{"role": r, "content": t} for r, t in reader.ro_query(READ_CHAT, {"chat": chat}).result_set]
    messages = [{"role": "system", "content": "You are a store assistant. Save lasting facts with the tools, "
                                              "one call per fact, with an exact quote.\n" + memory},
                *history, {"role": "user", "content": message}]
    reply = "(no model: a model would reply here)"
    for _ in range(10):
        if model is None:
            calls, scripted = list(scripted), ()
        else:
            out = model.chat.completions.create(model=os.getenv("MODEL", "openai:gpt-5.4-mini").split(":", 1)[-1],
                                                messages=messages, tools=SPECS).choices[0].message
            messages.append(out)
            calls, reply = [(c.function.name, c.function.arguments, c.id) for c in out.tool_calls or []], out.content
        if not calls:
            break
        for tool, args, call_id in calls:
            result = call_tool(turn, tool, args)
            print(f"tool {tool} {args} -> {result}")
            messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
    for role, text in (("user", message), ("assistant", reply or "")):
        graph.query(SAVE_MESSAGE, {"chat": chat, "role": role, "text": text, "ts": now_ms()})
    print("reply:", reply)
    print("written after the turn:", write_after_turn(graph, chat) or "nothing")   # step 3, after: write


USER_ID = 999_990          # the id your login gives; this one is kept apart from the demo's customers

if __name__ == "__main__":
    model, text = None, "I wear a medium, and I like outdoor stuff."
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        model, text = OpenAI(), " ".join(sys.argv[1:]) or text
    else:
        print("No OPENAI_API_KEY: set it (export OPENAI_API_KEY=...) to let a model pick the tools.")
    run_turn(USER_ID, "chat-1", text, model, scripted=[      # with no model: the calls a model would make
        ("save_size", json.dumps({"person": "me", "size": "M", "quote": "I wear a medium"}), "call-1"),
        ("like_style", json.dumps({"style": "outdoor", "quote": "I like outdoor stuff"}), "call-2")])
    run_turn(USER_ID, "chat-2", "What do you know about me?", model)      # a new chat reads the memory
