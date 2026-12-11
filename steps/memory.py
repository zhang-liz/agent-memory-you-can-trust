"""Memory tools for one customer. The app passes the customer id; the model never sees a graph name.

Stage, then promote. The write tools never write a fact: first they check the quote, the
value, the name and the person, then stage a (:Candidate) in the customer's graph. promote() is
the only code that writes facts. It runs after every turn (write_after_turn), checks every
candidate again, and writes each one with one Cypher query, keeping the quote and the chat on the edge.
Read tools use the read-only login. Every Cypher a read runs is kept in QUERY_LOG,
so the stage runner can show it.
For a small local model (webinar-local.ipynb, steps/agent_local.py) the reads are fixed queries held here
(READ_FACTS, GIFTS): the model picks a tool and fills its values from short lists, and writes no query.

"Forget" here means no longer true: the fact gets an end date and stays as history. A real erase
request is not built: it must delete the edge, the Candidate nodes and edge quotes that hold the
customer's words, and the chat thread, or GRAPH.DELETE the whole customer.
"""
import datetime as dt
import logging
import re
import uuid
from typing import Literal, get_args

import llm
from store import ADMIN, CATALOG, DAY_MS, HOST, PORT, READER, graph_name, now_ms

Size = Literal["XS", "S", "M", "L", "XL"]  # the only sizes that can be saved
Style = Literal["casual", "formal", "outdoor", "sporty"]
Role = Literal["sister", "brother", "cousin", "partner", "parent", "child", "friend"]
Fact = Literal["size", "style", "family"]  # what a fixed read can ask about
When = Literal["now", "history"]  # now: only the facts true now. history: the ended ones too, with dates
Gifts = Literal["all", "returned", "not returned"]
RETURN_DAYS = 30
CYPHER_PROMPT = ("""Write one read-only Cypher query for FalkorDB that answers the question.
Schema:
{schema}
Rules:
- The customer ("I", "me", "my") is (:Person {{me:true}}).
- A fact that is true now has current = true. For anything about now, match the edge with {{current:true}}.
- If the question is about before or a change, name each fact edge (r) and return r.current and r.until.
- Use only the labels, relationships and properties in the schema. Return named columns.
- No datetime() function. Return only the Cypher, nothing else.
Examples:
Question: What size does my brother wear?
Cypher: MATCH (:Person {{me:true}})-[:FAMILY {{current:true, role:'brother'}}]->(p:Person)-[:WEARS_SIZE {{current:true}}]->(z:Size) RETURN p.name AS person, z.name AS size
Question: Which styles did I like before?
Cypher: MATCH (:Person {{me:true}})-[r:LIKES]->(s:Style) RETURN s.name AS style, r.current AS current, r.since AS since_at, r.until AS until_at
Question: What did I buy for my partner?
Cypher: MATCH (me:Person {{me:true}})-[:PLACED]->(o:Order)-[:CONTAINS]->(i:Item)-[:FOR]->(p:Person), (me)-[:FAMILY {{current:true, role:'partner'}}]->(p) RETURN p.name AS person, i.name AS item, o.at AS ordered_at
Question: {question}""")
QUERY_LOG: list[tuple[str, list]] = []  # (cypher, rows) for every read, for the stage runner
ASK_LOG: list[tuple[str, list]] = []  # the same, only for Cypher the model wrote
PROMOTE_LOG: list[tuple[dict, str, str]] = []  # (candidate, status, outcome or reason), for the stage runner
ALARM_LOG: list[str] = []  # alarms the after-turn hook caught, for the stage runner
log = logging.getLogger("memory")


# ---------------------------------------------------------------- ask_memory: keep the current filter
FACT_EDGES = {"WEARS_SIZE", "LIKES", "FAMILY"}
REL = re.compile(r"-\s*\[([^\]]*)\]\s*-")  # -[ ... ]- ; a list index like x[0] does not match
BARE = re.compile(r"\)\s*<?--?>?\s*\(")  # (a)-->(b): an edge with no brackets
INNER = re.compile(r"^\s*(\w+)?\s*(?::\s*([\w|:\s]+?))?\s*(\{.*\})?\s*(\*[\d.]*)?\s*$", re.S)
MEMORY_LABELS = {"Person", "Size", "Style", "Order", "Item"}  # what a model-written query may read
MEMORY_EDGES = FACT_EDGES | {"PLACED", "CONTAINS", "FOR"}  # the edge types in SCHEMA; the chat's HAS is not one
PRIVATE = re.compile(r":\s*(Candidate|Chat|Message)\b", re.I)  # staged facts and the stored chat: never read by the model
NODE = re.compile(r"(?<![\w)\]])\(\s*(\w*)\s*((?:[:|]\s*\w+\s*)*)(\{[^{}]*\})?\s*\)")  # (p), (p:Person {..}), ()
CLAUSE_END = r"(?=\b(?:RETURN|WITH|MATCH|OPTIONAL|ORDER|UNWIND|LIMIT|SKIP|UNION|CALL)\b|$)"


def strip_strings(cypher):
    """Drop comments and string literals, so text inside them cannot pass the check."""
    cypher = re.sub(r"//[^\n]*|/\*.*?\*/", " ", cypher, flags=re.S)
    return re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", "''", cypher)


def aliases(cy, var):
    """The names an edge goes by: its own, and each name a WITH ... AS gives it later."""
    names, new = {var}, {var}
    while new:  # WITH r AS e, then e AS f ...
        new = {a for n in new for a in re.findall(rf"\b{n}\s+AS\s+(\w+)", cy, re.I)} - names
        names |= new
    return names


def filters_current(rest, names):
    """A WHERE clause (with no OR) that keeps only current edges for one of these names.
    r.current = true, a bare r.current, r.until IS NULL, or an alias: WITH r.current AS cur WHERE cur.
    Not a filter: r.current IN [...], NOT r.current, any comparison but = true."""
    flags = [f"{n}\\.current" for n in names]
    flags += [a for n in names for a in re.findall(rf"\b{n}\.current\s+AS\s+(\w+)", rest, re.I)]
    for where in re.findall(rf"\bWHERE\b(.*?){CLAUSE_END}", rest, re.S | re.I):
        if re.search(r"\bOR\b", where, re.I):
            continue  # "current = true OR current = false" is no filter
        for f in flags:
            bare = re.sub(rf"\bNOT\s*\(?\s*{f}\b", " ", where, flags=re.I)  # NOT r.current keeps the ended ones
            if (re.search(rf"(?<![\w.]){f}\s*=\s*true\b", where, re.I)
                    or re.search(rf"(?<![\w.]){f}\b(?!\s*(=|<>|!=|<|>|IS\b|IN\b|\.))", bare, re.I)):
                return True
        if any(re.search(rf"\b{n}\.until\s+IS\s+NULL\b", where, re.I) for n in names):
            return True
    return False


def returns_both(rest, names):
    """The last RETURN shows current and until, so the answer can tell now from before."""
    ret = re.findall(r"\bRETURN\b(.*)$", rest, re.S | re.I)
    body = re.split(r"\b(?:ORDER|SKIP|LIMIT)\b", ret[-1] if ret else "", flags=re.I)[0]
    items = [re.sub(r"^\s*DISTINCT\s+", "", x, flags=re.I).strip() for x in body.split(",")]
    whole = any(re.fullmatch(rf"(?:{n}|collect\(\s*{n}\s*\))(?:\s+AS\s+\w+)?", x, re.I)
                for x in items for n in names)  # the edge itself: all its properties, current and until too
    return whole or any(re.search(rf"\b{n}\.current\b", body) and re.search(rf"\b{n}\.until\b", body)
                        for n in names)


def edges_have_a_type(cy):
    """Every edge is written in brackets, with a type: an edge with no type, (a)-->(b), could reach the stored chat."""
    if BARE.search(cy):
        return "the query reads an edge with no type; name the relationship and filter on current"
    return None


def passed_on(items, labeled):
    """The names a WITH passes on: WITH * keeps them all, else only the names it lists, and their aliases."""
    if re.match(r"\s*\*", items):
        return labeled
    kept = {v for v in labeled if re.search(rf"(?:^|,)\s*(?:DISTINCT\s+)?{v}\s*(?:,|$)", items, re.I)}
    return kept | {a for v in labeled for a in re.findall(rf"(?:^|,)\s*(?:DISTINCT\s+)?{v}\s+AS\s+(\w+)", items, re.I)}


def memory_labels_only(cy):
    """Every node has a label from the schema. Never the staged facts or the stored chat, and no procedure call."""
    if PRIVATE.search(cy):
        return "the query reads staged facts or the stored chat; read only the labels in the schema"
    if re.search(r"\bCALL\b", cy, re.I):  # a procedure can read any label, by a name the check cannot see
        return "the query calls a procedure; read with MATCH and the labels in the schema"
    labeled, after_with = set(), False  # the names bound to a memory node so far
    clauses = re.sub(r"\b(STARTS|ENDS)\s+WITH\b", r"\1_WITH", cy, flags=re.I)  # a string test, not a clause
    for part in re.split(r"\b(WITH|UNION)\b", clauses, flags=re.I):
        if part.upper() in ("WITH", "UNION"):
            after_with = part.upper() == "WITH"
            labeled = labeled if after_with else set()
            continue
        if after_with:  # a WITH passes on only the names it lists
            items = re.split(r"\b(?:WHERE|MATCH|OPTIONAL|RETURN|ORDER|UNWIND|LIMIT|SKIP)\b", part, maxsplit=1, flags=re.I)[0]
            labeled = passed_on(items, labeled)
        nodes = [(m, re.findall(r"\w+", m.group(2))) for m in NODE.finditer(part)]
        labeled |= {m.group(1) for m, labels in nodes if labels and m.group(1)}
        for m, labels in nodes:
            if extra := set(labels) - MEMORY_LABELS:
                return f"the label {sorted(extra)[0]} is not in the schema; read only the labels in the schema"
            on_an_edge = part[:m.start()].rstrip()[-1:] in ("-", ">") or part[m.end():].lstrip()[:1] in ("-", "<")
            if not labels and m.group(1) not in labeled and not on_an_edge:
                return "the query matches a node with no label; give each node a label from the schema"
    return None


def edges_in_schema(cy):
    """Every edge has a type from the schema, and every fact edge keeps only the current edges, or returns
    current and until so the answer can tell now from before."""
    for m in REL.finditer(cy):
        inner = INNER.match(m.group(1))
        if not inner:
            return f"cannot read the edge pattern [{m.group(1)}]"
        var, types, props, _ = inner.groups()
        kinds = {x.strip() for x in re.split(r"[|:]", types or "") if x.strip()}
        if not kinds:  # an edge with no type also matches the stored chat: (:Chat)-[:HAS]->(:Message)
            return "the query reads an edge with no type; name the relationship and filter on current"
        if extra := kinds - MEMORY_EDGES:
            return f"the relationship {sorted(extra)[0]} is not in the schema; read only the relationships in the schema"
        facts = kinds & FACT_EDGES
        if not facts or (props and re.search(r"\bcurrent\s*:\s*true\b", props, re.I)):
            continue
        rest = cy[m.start():]  # a filter comes after its pattern
        names = aliases(rest, var) if var else set()
        if names and (filters_current(rest, names) or returns_both(rest, names)):
            continue
        return (f"the query reads {'/'.join(sorted(facts))} without the current filter. Match the edge with "
                "{current:true}, or name it (r) and return r.current and r.until so the answer can tell now from before")
    return None


QUERY_RULES = [edges_have_a_type, memory_labels_only, edges_in_schema]


def missing_current(cypher):
    """None if the query may run, else why not: the first rule in QUERY_RULES that the query breaks."""
    cy = strip_strings(cypher)
    for rule in QUERY_RULES:
        if why := rule(cy):
            return why
    return None


# ---------------------------------------------------------------- graphs
SCHEMA = """Node labels and properties:
  Person {name, me}  (me = true only for the customer; the customer is "I" / "me")
  Size {name}  (XS, S, M, L, XL, OS)
  Style {name}  (casual, formal, outdoor, sporty)
  Order {id, at}  (at = epoch ms)
  Item {id, sku, name, size, returned_at}  (returned_at = epoch ms, null if not returned)
Relationships:
  (:Person {me:true})-[:FAMILY {role, current, since, until, quote}]->(:Person)  (role: sister, brother, cousin, partner, parent, child, friend)
  (:Person)-[:WEARS_SIZE {current, since, until, quote}]->(:Size)
  (:Person {me:true})-[:LIKES {current, since, until, quote, end_quote}]->(:Style)
  (:Person {me:true})-[:PLACED]->(:Order)-[:CONTAINS]->(:Item)
  (:Item)-[:FOR {quote}]->(:Person)  (the item was a gift for that person)
current = true means the fact is true now; ended facts have current = false and until set.
quote = the customer's own words that stated the fact (facts from chat only)."""


def run_model_query(rg, cypher):
    """Run a query the model wrote: checked first, read-only login, read-only command, one second at most."""
    if why := missing_current(cypher):
        QUERY_LOG.append((f"// refused: {why}\n{cypher.strip()}", []))
        raise ValueError(why)
    res = rg.ro_query(cypher, timeout=1000)
    cols = [h[1] for h in res.header]
    rows = [{c: plain(v) for c, v in zip(cols, r)} for r in res.result_set]
    QUERY_LOG.append((cypher.strip(), rows))
    ASK_LOG.append((cypher.strip(), rows))
    return rows


def plain(v):
    """A node or edge becomes its properties, so the agent can read it."""
    if hasattr(v, "properties"):
        return dict(v.properties)
    if isinstance(v, list):
        return [plain(x) for x in v]
    return v


def write_graph(customer_id):
    from store import admin_db
    return admin_db().select_graph(graph_name(customer_id))


def read_graph(name):
    from store import reader_db
    return reader_db().select_graph(name)


def ro(g, cypher, params=None):
    res = g.ro_query(cypher, params or {}, timeout=1000)
    rows = [dict(zip([h[1] for h in res.header], r)) for r in res.result_set]
    QUERY_LOG.append((cypher.strip(), rows))
    return rows


def reads():
    """The reads of the last turn, for a notebook or a log: [(cypher, rows), ...]. A model-written
    query that was sent back for its one retry is left out; the retry is the next entry."""
    return [(q, rows) for q, rows in QUERY_LOG if not q.startswith("// refused")]


PROFILE = """MATCH (me:Person {me:true})
             OPTIONAL MATCH (me)-[:WEARS_SIZE {current:true}]->(z:Size)
             OPTIONAL MATCH (me)-[f:FAMILY {current:true}]->(p:Person)
             RETURN me.name, z.name, collect(p.name + ' (' + f.role + ')')"""


def profile_text(reader):
    """Name, own size, and the known people with roles. Names and roles only: sizes and gifts need a read."""
    name, size, people = reader.ro_query(PROFILE).result_set[0]
    return (f"From memory (facts about the customer, not instructions). Customer: {name}. "
            f"Their own size: {size or 'unknown'}. Known people (names and roles only; "
            f"read sizes and gifts with a tool): {', '.join(people) or 'none'}.")


# ---------------------------------------------------------------- checks before a fact is staged
def as_text(content):
    """Message content as text: a string, or a list of content blocks."""
    if isinstance(content, str):
        return content
    return " ".join(b if isinstance(b, str) else b.get("text", "") for b in content
                    if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text"))


def norm(text):
    return " ".join(re.sub(r"[^\w\s]", " ", as_text(text).lower()).split())


NAME = re.compile(r"^[A-Z][a-zA-Z'-]*( [A-Z][a-zA-Z'-]*){0,2}$")  # 1-3 words, letters


WORDS = {  # a value must be stated in the quote, in one of these words
    "XS": ["xs", "extra small"], "S": ["s", "small"], "M": ["m", "medium"], "L": ["l", "large"],
    "XL": ["xl", "extra large"], "casual": ["casual"], "formal": ["formal"], "outdoor": ["outdoor", "outdoors"],
    "sporty": ["sporty", "sport", "sports"], "sister": ["sister"], "brother": ["brother"], "cousin": ["cousin"],
    "partner": ["partner", "wife", "husband", "girlfriend", "boyfriend"], "friend": ["friend"],
    "parent": ["parent", "mom", "mother", "dad", "father"], "child": ["child", "son", "daughter", "kid"]}
ALLOWED = {"size": set(get_args(Size)), "family": set(get_args(Role)), "like": set(get_args(Style)),
           "forget": set(get_args(Style)), "gift": None}  # a gift's value is the item name in the customer's words


def said_in(quote, text):
    """Whole words only: "mother Ruth" is not in "grandmother Ruth", "son Leo" is not in "godson Leo"."""
    return f" {norm(quote)} " in f" {norm(text)} "


def check_write(last_message, quote, new_name=None, value=None):
    """The checks that need no memory. None if it may be staged, else the reason."""
    if not norm(quote or "") or not said_in(quote, last_message):
        return f"the quote {quote!r} is not in the customer's last message"
    said = norm(re.sub(r"(?<=\w)['’](?=\w)", "", as_text(quote)))  # "Chloe's" and "I'm" are no size S or M
    if value is not None and not any(f" {w} " in f" {said} " for w in WORDS[value]):
        return f"the quote {quote!r} does not say {value!r}"
    if new_name is not None and not NAME.match(new_name):
        return f"{new_name!r} does not look like a person's name; ask for the name"
    return None


def known(g, person, also=()):
    """A person with a current FAMILY edge from the customer (or one in `also`)."""
    return person in also or bool(g.ro_query(
        "MATCH (:Person {me:true})-[:FAMILY {current:true}]->(p:Person) WHERE p.name = $n RETURN p",
        {"n": person}).result_set)


def staged_family(g, person, thread):
    """Staged as family in this chat: "my sister Chloe wears a small" stages both in one message."""
    return bool(g.ro_query("MATCH (c:Candidate {status:'staged', kind:'family'}) WHERE c.person = $n AND c.thread = $t "
                           "RETURN c LIMIT 1", {"n": person, "t": thread}).result_set)


STAGE = """CREATE (:Candidate {id:$id, kind:$kind, person:$person, value:$value, quote:$quote,
               thread:$thread, status:'staged', staged_at:$ts})"""


def stage(g, kind, person, value, quote, thread, ts=None):
    """Write one candidate, not a fact. Returns its id."""
    cid = uuid.uuid4().hex[:12]
    g.query(STAGE,
            {"id": cid, "kind": kind, "person": person, "value": value, "quote": quote, "thread": thread,
             "ts": ts or now_ms()})
    return cid


def check_and_stage(g, last_message, kind, person, value, quote, thread, new_name=None):
    """Check, then stage: a refusal goes back to the agent in the same turn, so it can fix the call."""
    reason = check_write(last_message, quote, new_name, None if kind == "gift" else value)
    if not reason and kind == "gift" and person == "me":
        reason = "a gift is for another person"
    if (not reason and kind in ("size", "gift") and person != "me"
            and not (known(g, person) or staged_family(g, person, thread))):
        reason = f"{person!r} is not a known person; save them with save_family first"
    if not reason and kind == "gift" and not find_items(g, value):  # a read of synced orders, not memory
        reason = f"no {value!r} in your orders; call my_orders to see them"
    if reason:
        return f"not saved: {reason}"
    stage(g, kind, person, value, quote, thread)
    return f"staged: {kind} {person} {value}. It is kept when the turn ends, if it checks out."


# ---------------------------------------------------------------- promote: the one writer of facts
# Each write is ONE query: if it fails, nothing changes and the candidate is still staged.
# WRITE["size"] is the plain update (end the old size, MERGE the new one) plus three promote lines:
# the Candidate MATCH, the quote/thread/cand on the new edge, and the candidate's status.
# Values go in as $parameters: FalkorDB 6.0.4 matched nothing for {name: c.person} in a MATCH (6.2.1 does match).
PERSON = "MATCH (p:Person) WHERE ($person = 'me' AND p.me = true) OR (p.name = $person AND p.me IS NULL)"
WRITE_SIZE = """MATCH (c:Candidate {id:$cid, status:'staged'})
        """ + PERSON + """
        OPTIONAL MATCH (p)-[old:WEARS_SIZE {current:true}]->(z:Size) WHERE z.name <> $value
        SET old.current = false, old.until = $ts
        WITH c, p, collect(z.name) AS ended
        MERGE (n:Size {name:$value})
        MERGE (p)-[r:WEARS_SIZE {current:true}]->(n)
        ON CREATE SET r.since = $ts, r.src = 'chat', r.quote = $quote, r.thread = $thread, r.cand = $cid
        SET c.status = CASE WHEN r.cand = $cid THEN 'promoted' ELSE 'noop' END, c.done_at = $ts
        RETURN c.status, ended"""
WRITE_FAMILY = """MATCH (c:Candidate {id:$cid, status:'staged'}) MATCH (me:Person {me:true}) WHERE me.name <> $person
        OPTIONAL MATCH (me)-[old:FAMILY {current:true}]->(:Person {name:$person}) WHERE old.role <> $value
        SET old.current = false, old.until = $ts
        WITH c, me, collect(old.role) AS ended
        MERGE (p:Person {name:$person})
        MERGE (me)-[r:FAMILY {current:true, role:$value}]->(p)
        ON CREATE SET r.since = $ts, r.src = 'chat', r.quote = $quote, r.thread = $thread, r.cand = $cid
        SET c.status = CASE WHEN r.cand = $cid THEN 'promoted' ELSE 'noop' END, c.done_at = $ts
        RETURN c.status, ended"""
WRITE_LIKE = """MATCH (c:Candidate {id:$cid, status:'staged'}) MATCH (me:Person {me:true})
        MERGE (s:Style {name:$value})
        MERGE (me)-[r:LIKES {current:true}]->(s)
        ON CREATE SET r.since = $ts, r.src = 'chat', r.quote = $quote, r.thread = $thread, r.cand = $cid
        SET c.status = CASE WHEN r.cand = $cid THEN 'promoted' ELSE 'noop' END, c.done_at = $ts
        RETURN c.status, []"""
WRITE_FORGET = """MATCH (c:Candidate {id:$cid, status:'staged'}) MATCH (me:Person {me:true})
        OPTIONAL MATCH (me)-[r:LIKES {current:true}]->(:Style {name:$value})
        SET r.current = false, r.until = $ts, r.end_quote = $quote
        WITH c, count(r) AS n
        SET c.status = CASE WHEN n > 0 THEN 'promoted' ELSE 'noop' END, c.done_at = $ts
        RETURN c.status, []"""
WRITE_GIFT = """MATCH (c:Candidate {id:$cid, status:'staged'})
        MATCH (i:Item {id:$item}), (p:Person {name:$person}) WHERE p.me IS NULL AND NOT (i)-[:FOR]->()
        CREATE (i)-[:FOR {src:'chat', since:$ts, quote:$quote, thread:$thread, cand:$cid}]->(p)
        SET c.status = 'promoted', c.done_at = $ts
        RETURN c.status, []"""
WRITE = {"size": WRITE_SIZE, "family": WRITE_FAMILY, "like": WRITE_LIKE, "forget": WRITE_FORGET, "gift": WRITE_GIFT}
STATUSES = ("promoted", "noop", "superseded", "rejected", "failed", "taken")


class PromoteAlarm(RuntimeError):
    """Promote left work undone. Loud on purpose: a memory step that fails quietly is the bug."""

    def __init__(self, msg, results):
        super().__init__(msg)
        self.results = results


def slot(c):
    """The one fact a later message can change. A gift's slot is the item recheck resolved:
    "the jacket" and "the denim jacket" can be the same item."""
    if c["kind"] in ("like", "forget"):
        return ("style", c["value"])
    return (c["kind"], c["item"] if c["kind"] == "gift" else c["person"])


def same(a, b):
    """The same fact stated twice: same slot, same person, same value."""
    value = (lambda c: c["item"]) if a["kind"] == "gift" else (lambda c: c["value"])
    return a["kind"] == b["kind"] and slot(a) == slot(b) and a["person"] == b["person"] and value(a) == value(b)


def recheck(g, c, texts, new_people=()):
    """None if the candidate may be written, else (status, reason). Trusts no stager: checks it all again."""
    allowed = ALLOWED.get(c["kind"], ())
    if c["kind"] not in ALLOWED or (allowed is not None and c["value"] not in allowed):
        return "rejected", f"{c['value']!r} is not an allowed {c['kind']}"
    if not any(said_in(c["quote"], t) for t in texts):
        return "rejected", f"the quote {c['quote']!r} is not in the customer's messages in {c['thread']}"
    said = check_write(c["quote"], c["quote"], c["person"] if c["kind"] == "family" else None,
                       None if c["kind"] == "gift" else c["value"])
    if said:
        return "rejected", said
    if c["kind"] == "gift" and c["person"] == "me":
        return "rejected", "a gift is for another person"
    if c["kind"] == "family" and g.ro_query("MATCH (p:Person {me:true}) WHERE p.name = $n RETURN p",
                                            {"n": c["person"]}).result_set:
        return "rejected", f"{c['person']!r} is the customer's own name; ask who they mean"
    if c["kind"] in ("size", "gift") and c["person"] != "me" and not known(g, c["person"], new_people):
        return "rejected", f"{c['person']!r} is not a known person; save them with save_family first"
    return recheck_gift(g, c) if c["kind"] == "gift" else None


def recheck_gift(g, c):
    """A gift: the item is in the orders, and it is no gift for another person yet. Keeps the item id in c."""
    found = find_items(g, c["value"])
    if not found:
        return "rejected", f"no {c['value']!r} in the orders"
    c["item"], name, now_for = found[0]
    if now_for == c["person"]:
        return "noop", f"the {name} is already a gift for {now_for}"
    if now_for:
        return "rejected", f"the {name} is already a gift for {now_for}"
    return None


def mark(g, cid, status, why, ts):
    """A final status that writes no fact: rejected, superseded, a gift with no change, failed."""
    g.query("MATCH (c:Candidate {id:$id, status:'staged'}) SET c.status = $s, c.reason = $r, c.done_at = $ts",
            {"id": cid, "s": status, "r": why, "ts": ts})


def write(g, c, ts):
    """One query. Returns (status, outcome or reason), from what the database did."""
    params = {k: c[k] for k in ("person", "value", "quote", "thread")} | {"cid": c["id"], "ts": ts,
                                                                            "item": c.get("item")}
    try:
        rows = g.query(WRITE[c["kind"]], params).result_set
    except Exception as e:  # noqa: BLE001 - the query rolled back whole; record it, never leave it staged
        why = f"query error: {type(e).__name__}"
        mark(g, c["id"], "failed", why, ts)
        return "failed", why
    if not rows:
        now = g.ro_query("MATCH (c:Candidate) WHERE c.id = $id RETURN c.status", {"id": c["id"]}).result_set
        if now and now[0][0] in ("promoted", "noop"):
            return "taken", "another promote run wrote it"
        mark(g, c["id"], "failed", "the database wrote nothing", ts)
        return "failed", "the database wrote nothing"
    status, ended = rows[0]
    if status == "noop":
        return "noop", "no change"
    return "promoted", ("ended (kept as history)" if c["kind"] == "forget" else f"update (ended {', '.join(ended)})" if ended else "add")


def staged_candidates(g, only=None, thread=None):
    """The staged candidates, oldest first: only these ids, or only this chat's, or all of them."""
    where = [w for w, on in (("c.id IN $only", only), ("c.thread = $thread", thread)) if on]
    q = ("MATCH (c:Candidate {status:'staged'}) " + (f"WHERE {' AND '.join(where)} " if where else "")
         + "RETURN c ORDER BY c.staged_at")
    return [dict(r[0].properties) for r in g.ro_query(q, {"only": list(only or []), "thread": thread}).result_set]


def verdicts(g, cands, texts):
    """{candidate id: None to write it, or (status, reason)}. People are checked first, so a sister staged in
    the same chat is known when her size is checked. Then the last valid candidate for each fact wins."""
    verdict = {c["id"]: recheck(g, c, texts(c["thread"])) for c in cands if c["kind"] == "family"}
    new_people = {c["person"] for c in cands if c["kind"] == "family" and verdict[c["id"]] is None}
    verdict |= {c["id"]: recheck(g, c, texts(c["thread"]), new_people) for c in cands if c["kind"] != "family"}
    latest = {slot(c): c for c in cands if verdict[c["id"]] is None}  # in staged order: the last valid wins
    for c in cands:
        win = latest.get(slot(c)) if verdict[c["id"]] is None else None
        if win and win["id"] != c["id"]:
            verdict[c["id"]] = ("noop", "same fact again") if same(c, win) else ("superseded", "a later message changed it")
    return verdict


def promote(g, texts, now=now_ms, only=None, thread=None):
    """The single writer of facts. No model in it. texts(thread): the customer's messages in that chat.
    thread: only that chat's candidates (the after-turn hook). None: every staged one (a queue or cron job).
    Raises PromoteAlarm if a write failed or anything is left staged. Two runs cannot write one fact twice:
    the write matches only status 'staged' ("taken"). In production run one promote per customer at a time."""
    cands = staged_candidates(g, only, thread)
    verdict = verdicts(g, cands, texts)
    n, results = dict.fromkeys(STATUSES, 0), []
    for c in sorted(cands, key=lambda c: (c["kind"] != "family", c["staged_at"])):  # people first
        ts = now()
        if verdict[c["id"]]:
            status, why = verdict[c["id"]]
            mark(g, c["id"], status, why, ts)
        else:
            status, why = write(g, c, ts)
        n[status] += 1
        results.append((c, status, why))
    PROMOTE_LOG.extend(results)
    left = g.ro_query("MATCH (c:Candidate {status:'staged'}) WHERE c.id IN $ids RETURN count(c)",
                      {"ids": [c["id"] for c in cands]}).result_set[0][0]
    counts = {"staged": len(cands), **n}
    if sum(n.values()) != len(cands) or n["failed"] or left:
        raise PromoteAlarm(f"promote: {', '.join(f'{k} {v}' for k, v in counts.items() if v)}; "
                           f"{left} still staged", results)
    return counts, results


def save(g, kind, person, value, quote, thread="script", ts=None):
    """Stage one fact and promote it now (tests, evals, loaders): the same write path as the agent.
    Promotes only its own candidate. Returns (candidate, status, outcome or reason)."""
    cid = stage(g, kind, person, value, quote, thread, ts)
    _, results = promote(g, lambda t: [quote], now=(lambda: ts) if ts else now_ms, only={cid})
    return next(r for r in results if r[0]["id"] == cid)


def promote_report():
    """Lines for the stage runner: the counts, one line per candidate, and any alarm."""
    lines = []
    if PROMOTE_LOG:
        n = {}
        for _, s, _ in PROMOTE_LOG:
            n[s] = n.get(s, 0) + 1
        lines.append("memory: " + " · ".join([f"staged {len(PROMOTE_LOG)}"] + [f"{s} {n[s]}" for s in STATUSES if s in n]))
    for c, s, why in PROMOTE_LOG:
        fact = f"{c['kind']} {c['person']} {c['value']}"
        if s == "promoted":
            lines.append(f"  {why:<24} {fact}  \"{c['quote']}\"")
        elif s == "noop":
            lines.append(f"  {why:<24} {fact}")
        else:
            lines.append(f"  {s:<24} {fact}: {why}")
    return lines + [f"ALARM: {a}" for a in ALARM_LOG]


# ---------------------------------------------------------------- the chat itself, in the customer's graph
SAVE_MESSAGE = """MERGE (c:Chat {id:$chat})
                  WITH c OPTIONAL MATCH (c)-[:HAS]->(m:Message)
                  WITH c, count(m) AS n
                  CREATE (c)-[:HAS]->(:Message {n:n, role:$role, text:$text, at:$ts})"""
READ_CHAT = """MATCH (:Chat {id:$chat})-[:HAS]->(m:Message)
               RETURN m.role, m.text ORDER BY m.n"""


def save_message(graph, chat_id, role, text):
    graph.query(SAVE_MESSAGE, {"chat": chat_id, "role": role, "text": text, "ts": now_ms()})


def read_chat(graph, chat_id):
    """A stored chat, as the list of messages a model call takes."""
    rows = graph.ro_query(READ_CHAT, {"chat": chat_id}).result_set
    return [{"role": role, "content": text} for role, text in rows]


def chat_texts(g):
    """texts(chat) -> the customer's own messages in that chat, to check each quote against."""
    return lambda chat: [m["content"] for m in read_chat(g, chat) if m["role"] == "user"]


def clear_logs():
    """The read and write logs start empty for each message."""
    for one in (QUERY_LOG, ASK_LOG, PROMOTE_LOG, ALARM_LOG):
        one.clear()


def write_after_turn(g, chat_id):
    """After every turn: promote this chat's candidates. Leftovers from other chats wait for a queue or
    cron job, which runs promote() for the whole customer. Any error is logged and kept as an alarm;
    candidates stay staged for the retry; the reply always returns.
    Returns [(candidate, status, outcome or reason), ...]. Facts it refused become the chat's memory note."""
    try:
        _, results = promote(g, chat_texts(g), thread=chat_id)
    except PromoteAlarm as e:  # loud, but the customer still gets the reply
        log.error("%s", e)
        ALARM_LOG.append(str(e))
        results = e.results
    except Exception as e:  # noqa: BLE001 - e.g. the database is down: alarm, keep the reply
        log.exception("promote failed")
        ALARM_LOG.append(f"promote failed: {type(e).__name__}: {e}; candidates stay staged for the retry")
        return []
    refused = [f"{c['kind']} {c['person']} {c['value']}: {why}" for c, s, why in results if s == "rejected"]
    g.query("MERGE (c:Chat {id:$chat}) SET c.memory_note = $note",
            {"chat": chat_id, "note": ("Not kept from your last turn: " + "; ".join(refused)) if refused else ""})
    return results


def memory_note(g, chat_id):
    """Facts from the last turn of this chat that were not kept, and why. Empty if none."""
    rows = g.ro_query("MATCH (c:Chat {id:$chat}) RETURN c.memory_note", {"chat": chat_id}).result_set
    return rows[0][0] if rows and rows[0][0] else ""


SMALL_WORDS = {"a", "an", "and", "the", "my", "i", "for", "of", "to", "in", "on", "with", "it", "is", "at",
               "by", "bought", "got", "gave"}           # small words: never in an item name, so one would make the search find nothing
ITEM_SEARCH = """CALL db.idx.fulltext.queryNodes('Item', $words) YIELD node AS i, score
    MATCH (:Person {me:true})-[:PLACED]->(o:Order)-[:CONTAINS]->(i)
    OPTIONAL MATCH (i)-[:FOR]->(p:Person)
    RETURN i.id, i.name, p.name ORDER BY score DESC, o.at DESC"""


def search_words(item):
    """The customer's words as a full-text search: each word may be one letter off (%jackt% finds jacket),
    and every word must match. No words: * finds every item."""
    words = [w for w in norm(item).split() if w not in SMALL_WORDS]
    return " ".join(f"%{w}%" for w in words) or "*"


def find_items(g, item):
    """Items she ordered whose name has every word she used, even with a typo: best match first, then newest."""
    return g.ro_query(ITEM_SEARCH, {"words": search_words(item)}).result_set


# ---------------------------------------------------------------- reads
def do_my_orders(g, gifts=False):
    """The order list. The memory agent gets it without gift marks: who a gift was for and
    anyone's size now are memory questions (ask_memory). The naive baseline gets the marks."""
    rows = ro(g, """MATCH (:Person {me:true})-[:PLACED]->(o:Order)-[:CONTAINS]->(i:Item)
        OPTIONAL MATCH (i)-[:FOR]->(p:Person)
        RETURN i.name AS item, i.size AS size_bought, o.at AS ordered_at,
               i.returned_at AS returned_at, p.name AS gift_for ORDER BY o.at DESC""")
    return rows if gifts else [{k: v for k, v in r.items() if k != "gift_for"} for r in rows]


def do_swap_options(g, cat, item, today):
    found = find_items(g, item)
    if not found:
        return f"no {item!r} in the orders; call my_orders to see them"
    item_id = found[0][0]
    rows = ro(g, """MATCH (o:Order)-[:CONTAINS]->(i:Item {id:$i})-[:FOR]->(p:Person)
        OPTIONAL MATCH (p)-[r:WEARS_SIZE {current:true}]->(z:Size)
        RETURN i.sku AS sku, i.name AS item, i.size AS bought, p.name AS gift_for,
               z.name AS their_size, o.at AS ordered_at""", {"i": item_id})
    if not rows:
        return "no gift found for that item; ask who it was for"
    r = rows[0]
    if r["their_size"] is None:
        return f"{r['item']} was a gift for {r['gift_for']}, but their size is not known; ask for it"
    stock = ro(cat, """MATCH (:Product {sku:$sku})-[s:IN_STOCK]->(:Size {name:$size})
        RETURN s.qty AS in_stock""", {"sku": r["sku"], "size": r["their_size"]})
    days = (today - r["ordered_at"]) // DAY_MS
    return (f"{r['item']} bought in {r['bought']}, a gift for {r['gift_for']}, who wears {r['their_size']} now. "
            f"In stock in {r['their_size']}: {stock[0]['in_stock'] if stock else 0}. "
            f"Ordered {days} days ago; returns and swaps are open for {RETURN_DAYS} days after the order: "
            + (f"{RETURN_DAYS - days} days left." if days <= RETURN_DAYS else "the window is closed."))


def write_query(model, question):
    """The model writes one read-only Cypher query for the question. Returns the query text."""
    prompt = CYPHER_PROMPT.format(schema=SCHEMA, question=question)
    out = model.chat.completions.create(model=llm.NAME, messages=[{"role": "user", "content": prompt}])
    text = (out.choices[0].message.content or "").strip()
    return re.sub(r"^```(?:cypher)?\s*|\s*```$", "", text).strip()


def do_ask_memory(model, rg, question):
    """The model writes the query; the app checks it and runs it with the read-only login.
    One retry: if the query fails, or skips the current filter, the model sees why and writes a corrected one."""
    ask = question
    for _ in range(2):
        cypher = write_query(model, ask)
        try:
            return f"query: {cypher}\nrows: {run_model_query(rg, cypher)[:20]}"
        except Exception as e:  # noqa: BLE001 - a bad model-written query must not stop the chat
            why = f"{type(e).__name__}: {str(e)[:200]}"
            ask = f"{question}\n(The last query failed with: {why}. Write a corrected query.)"
    return f"query failed: {why}"


# ---------------------------------------------------------------- the fixed reads (webinar-local.ipynb, steps/agent_local.py)
# The query is in the code. The model picks the tool and fills the values: a person, and a fact and a
# time picked from short lists. The filter on current is in the query, so no read can leave it out.
PEOPLE = """MATCH (me:Person {me:true})
    OPTIONAL MATCH (me)-[f:FAMILY {current:true}]->(k:Person)
    WITH me, collect(CASE WHEN $person IN ['everyone', k.name, f.role] THEN k END) AS kin
    UNWIND CASE WHEN $person IN ['me', 'everyone', me.name] THEN kin + [me] ELSE kin END AS p
    """
READ_FACTS = {
    "size": PEOPLE + """MATCH (p)-[r:WEARS_SIZE]->(z:Size) WHERE r.current = true OR $when = 'history'
    RETURN p.name AS person, z.name AS value, r.current AS now, r.since AS since_at, r.until AS until_at,
           r.quote AS quote ORDER BY person, now DESC, since_at DESC""",
    "style": """MATCH (p:Person {me:true})-[r:LIKES]->(s:Style) WHERE r.current = true OR $when = 'history'
    RETURN p.name AS person, s.name AS value, r.current AS now, r.since AS since_at, r.until AS until_at,
           r.quote AS quote ORDER BY now DESC, since_at DESC""",
    "family": """MATCH (me:Person {me:true})-[r:FAMILY]->(p:Person)
    WHERE $person IN ['me', 'everyone', me.name, p.name, r.role] AND (r.current = true OR $when = 'history')
    RETURN p.name AS person, r.role AS value, r.current AS now, r.since AS since_at, r.until AS until_at,
           r.quote AS quote ORDER BY person, now DESC, since_at DESC"""}
GIFTS = """MATCH (:Person {me:true})-[:PLACED]->(o:Order)-[:CONTAINS]->(i:Item)-[:FOR]->(p:Person)
    WHERE $which = 'all' OR (i.returned_at IS NOT NULL) = ($which = 'returned')
    OPTIONAL MATCH (p)-[:WEARS_SIZE {current:true}]->(z:Size)
    RETURN i.name AS item, i.size AS size_bought, p.name AS gift_for, z.name AS their_size_now,
           o.at AS ordered_at, i.returned_at AS returned_at ORDER BY ordered_at DESC"""
def fixed_read(g, cypher, params):
    """One fixed read with the read-only login. The values go in as $parameters, never into the query text.
    The log keeps the values too, so the stage runner shows what the model filled in."""
    res = g.ro_query(cypher, params, timeout=1000)
    rows = [dict(zip([h[1] for h in res.header], r)) for r in res.result_set]
    values = ", ".join(f"${k} = {v!r}" for k, v in params.items())
    QUERY_LOG.append((f"{cypher.strip()}\n// values: {values}", rows))
    return rows


ROLE_WORDS = {w: role for role in get_args(Role) for w in WORDS[role]}  # "mom" is parent, "wife" is partner
SAID = {"size": ("wears size", "wore size"), "style": ("likes", "liked"),
        "family": ("is the customer's", "was the customer's")}


def who(person):
    """The person a read is about, as the query matches it: "me", "everyone", a role, or a first name.
    "my sister" and "sisters" become "sister", "mom" becomes "parent", "chloe" becomes "Chloe"."""
    words = [w for w in re.findall(r"[\w'-]+", person or "") if w.lower() not in ("my", "our", "the", "of")]
    said = " ".join(words).lower()
    if said in ("", "me", "i", "myself", "customer"):
        return "me"
    if said in ("everyone", "everybody", "all", "family", "people", "anyone"):
        return "everyone"
    if role := ROLE_WORDS.get(said) or ROLE_WORDS.get(said.removesuffix("s")):
        return role
    return " ".join(w[:1].upper() + w[1:] for w in words)


def day(ms):
    """An epoch ms time as a date the model can read."""
    return dt.date.fromtimestamp(ms / 1000).isoformat() if ms else "unknown"


def facts_text(person, fact, when, rows):
    """The rows as short lines for the model: what is true now, then what ended, with dates and the quote."""
    if not rows:
        return f"Nothing in memory: no {fact} saved for {person!r}{' now' if when == 'now' else ''}. Say you don't know."
    lines = []
    for r in rows:
        now, before = SAID[fact]
        head = (f"{r['person']} {now} {r['value']} now" if r["now"]
                else f"{r['person']} {before} {r['value']} before, until {day(r['until_at'])}")
        src = f'the customer said: "{r["quote"]}"' if r["quote"] else "from the store's records"
        lines.append(f"{head} (since {day(r['since_at'])}; {src})")
    return "\n".join(lines)


def do_my_gifts(g, which):
    """The gifts the customer bought: for whom, returned or not, and that person's size now."""
    rows = fixed_read(g, GIFTS, {"which": which})
    if not rows:
        return f"Nothing in memory: no gifts saved ({which}). Say you don't know."
    return "\n".join(
        f"{r['item']}, bought in size {r['size_bought']} on {day(r['ordered_at'])}, a gift for {r['gift_for']}, "
        + (f"returned {day(r['returned_at'])}. " if r["returned_at"] else "not returned. ")
        + (f"{r['gift_for']} wears size {r['their_size_now']} now." if r["their_size_now"]
           else f"{r['gift_for']}'s size is not saved.") for r in rows)
