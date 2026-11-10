"""Memory tools for one customer. The app passes the customer id; the model never sees a graph name.

Write tools take a short quote from the customer and go through check_write() first.
Read tools use the read-only login. Every Cypher a read runs is kept in QUERY_LOG,
so the stage runner can show it.
"""
import re
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_falkordb import FalkorDBGraph
from langchain_falkordb.chains import FalkorDBQAChain

from store import ADMIN, CATALOG, DAY_MS, HOST, PORT, READER, graph_name, now_ms

Size = Literal["XS", "S", "M", "L", "XL"]  # the schema is the write policy
Style = Literal["casual", "formal", "outdoor", "sporty"]
Role = Literal["sister", "brother", "cousin", "partner", "parent", "child", "friend"]
RETURN_DAYS = 30
CYPHER_PROMPT = PromptTemplate.from_template("""Write one read-only Cypher query for FalkorDB that answers the question.
Schema:
{schema}
Rules:
- The customer ("I", "me", "my") is (:Person {{me:true}}).
- A fact that is true now has current = true. For anything about now, match the edge with {{current:true}}.
- Use only the labels, relationships and properties in the schema. Return named columns.
- No datetime() function. Return only the Cypher, nothing else.
Question: {question}""")
QUERY_LOG: list[tuple[str, list]] = []  # (cypher, rows) for every read, for the stage runner
ASK_LOG: list[tuple[str, list]] = []  # the same, only for Cypher the model wrote (ask_memory)


# ---------------------------------------------------------------- graphs
class ReadOnlyFalkorDBGraph(FalkorDBGraph):
    """Sends only GRAPH.RO_QUERY, names each column, and uses a fixed schema written in code.

    The stock class refreshes the schema with write queries (they fail on the read-only login)
    and returns bare rows, so the QA chain's answer step cannot read them.
    """
    SCHEMA = """Node labels and properties:
  Person {name, me}  (me = true only for the customer; the customer is "I" / "me")
  Size {name}  (XS, S, M, L, XL, OS)
  Style {name}  (casual, formal, outdoor, sporty)
  Order {id, at}  (at = epoch ms)
  Item {id, sku, name, size, returned_at}  (returned_at = epoch ms, null if not returned)
Relationships:
  (:Person {me:true})-[:FAMILY {role, current, since, until}]->(:Person)
  (:Person)-[:WEARS_SIZE {current, since, until}]->(:Size)
  (:Person {me:true})-[:LIKES {current, since, until}]->(:Style)
  (:Person {me:true})-[:PLACED]->(:Order)-[:CONTAINS]->(:Item)
  (:Item)-[:FOR]->(:Person)  (the item was a gift for that person)
current = true means the fact is true now; ended facts have current = false and until set."""

    def refresh_schema(self):
        self.schema = self.SCHEMA

    def query(self, query, params=None):
        res = self._graph.ro_query(query, params or {}, timeout=1000)
        cols = [h[1] for h in res.header]
        rows = [{c: _plain(v) for c, v in zip(cols, r)} for r in res.result_set]
        QUERY_LOG.append((query.strip(), rows))
        ASK_LOG.append((query.strip(), rows))
        return rows


def _plain(v):
    """A node or edge becomes its properties, so the QA chain's answer step can read it."""
    if hasattr(v, "properties"):
        return dict(v.properties)
    if isinstance(v, list):
        return [_plain(x) for x in v]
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


# ---------------------------------------------------------------- check before keep
def _norm(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


NAME = re.compile(r"^[A-Z][a-zA-Z'-]*( [A-Z][a-zA-Z'-]*){0,2}$")  # 1-3 words, letters


WORDS = {  # a value must be stated in the quote, in one of these words
    "XS": ["xs", "extra small"], "S": ["s", "small"], "M": ["m", "medium"], "L": ["l", "large"],
    "XL": ["xl", "extra large"], "casual": ["casual"], "formal": ["formal"], "outdoor": ["outdoor", "outdoors"],
    "sporty": ["sporty", "sport", "sports"], "sister": ["sister"], "brother": ["brother"], "cousin": ["cousin"],
    "partner": ["partner", "wife", "husband", "girlfriend", "boyfriend"], "friend": ["friend"],
    "parent": ["parent", "mom", "mother", "dad", "father"], "child": ["child", "son", "daughter", "kid"]}


def check_write(g, last_message, quote, person=None, new_name=None, value=None):
    """Return None if the write may be saved, else the reason it is refused."""
    if not quote or _norm(quote) not in _norm(last_message):
        return f"the quote {quote!r} is not in the customer's last message"
    if value is not None and not any(f" {w} " in f" {_norm(quote)} " for w in WORDS[value]):
        return f"the quote {quote!r} does not say {value!r}"
    if new_name is not None and not NAME.match(new_name):
        return f"{new_name!r} does not look like a person's name; ask for the name"
    if person is not None and person != "me" and not g.query(
            "MATCH (:Person {me:true})-[:FAMILY {current:true}]->(p:Person {name:$n}) RETURN p",
            {"n": person}).result_set:
        return f"{person!r} is not a known person; save them with save_family first"
    return None


def last_human(runtime: ToolRuntime) -> str:
    msgs = runtime.state["messages"]
    return next((m.content for m in reversed(msgs) if isinstance(m, HumanMessage)), "")


# ---------------------------------------------------------------- writes (testable without a model)
def _person(person):
    return "MATCH (p:Person {me:true})" if person == "me" else "MATCH (p:Person {name:$person}) WHERE p.me IS NULL"


def do_save_size(g, person, size, ts):
    ended = g.query(_person(person) + """
        MATCH (p)-[r:WEARS_SIZE {current:true}]->(z:Size) WHERE z.name <> $size
        SET r.current = false, r.until = $ts RETURN z.name""",
        {"person": person, "size": size, "ts": ts}).result_set
    added = g.query(_person(person) + """
        MERGE (z:Size {name:$size})
        MERGE (p)-[r:WEARS_SIZE {current:true}]->(z)
        ON CREATE SET r.since = $ts, r.src = 'chat'
        RETURN r.since = $ts""", {"person": person, "size": size, "ts": ts}).result_set[0][0]
    if ended:
        return f"updated: {person} wears {size} (ended {ended[0][0]})"
    return f"added: {person} wears {size}" if added else f"no change: {person} already wears {size}"


def do_save_family(g, name, role, ts):
    ended = g.query("""MATCH (:Person {me:true})-[r:FAMILY {current:true}]->(:Person {name:$n})
        WHERE r.role <> $role SET r.current = false, r.until = $ts RETURN r.role""",
        {"n": name, "role": role, "ts": ts}).result_set
    added = g.query("""MATCH (me:Person {me:true})
        MERGE (p:Person {name:$n})
        MERGE (me)-[r:FAMILY {current:true, role:$role}]->(p)
        ON CREATE SET r.since = $ts, r.src = 'chat'
        RETURN r.since = $ts""", {"n": name, "role": role, "ts": ts}).result_set[0][0]
    if ended:
        return f"updated: {name} is your {role} (ended {ended[0][0]})"
    return f"added: {name} is your {role}" if added else f"no change: {name} is already your {role}"


def do_like_style(g, style, ts):
    added = g.query("""MATCH (me:Person {me:true}) MERGE (s:Style {name:$s})
        MERGE (me)-[r:LIKES {current:true}]->(s)
        ON CREATE SET r.since = $ts, r.src = 'chat'
        RETURN r.since = $ts""", {"s": style, "ts": ts}).result_set[0][0]
    return f"added: likes {style}" if added else f"no change: already likes {style}"


def do_forget_style(g, style, ts):
    ended = g.query("""MATCH (:Person {me:true})-[r:LIKES {current:true}]->(:Style {name:$s})
        SET r.current = false, r.until = $ts RETURN count(r)""", {"s": style, "ts": ts}).result_set[0][0]
    return f"deleted: no longer likes {style} (ended, kept as history)" if ended else f"no change: did not like {style}"


def find_items(g, item):
    """Items whose name has every word the customer used ("the denim jacket"), newest first."""
    words = [w for w in _norm(item).split() if w not in {"the", "my", "a", "an", "i", "bought"}]
    rows = g.ro_query("""MATCH (:Person {me:true})-[:PLACED]->(o:Order)-[:CONTAINS]->(i:Item)
        OPTIONAL MATCH (i)-[:FOR]->(p:Person)
        RETURN i.id, i.name, p.name ORDER BY o.at DESC""").result_set
    return [r for r in rows if all(w in _norm(r[1]) for w in words)]


def do_mark_gift(g, item, person, ts):
    """item: the item's name as the customer says it ("the denim jacket"). The newest match wins."""
    rows = find_items(g, item)
    if not rows:
        return f"not saved: no {item!r} in your orders; call my_orders to see them"
    iid, name, now_for = rows[0]
    if now_for == person:
        return f"no change: the {name} is already a gift for {person}"
    if now_for is not None:
        return f"not saved: the {name} is already a gift for {now_for}"
    made = g.query("""MATCH (i:Item {id:$i}), (p:Person {name:$p}) WHERE p.me IS NULL
        CREATE (i)-[:FOR {src:'chat', since:$ts}]->(p)""", {"i": iid, "p": person, "ts": ts}).relationships_created
    if not made:  # report what the database did, never assume the write landed
        return f"not saved: {person!r} is not a known person; save them with save_family first"
    return f"added: the {name} (item {iid}) was a gift for {person}"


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
            f"Ordered {days} days ago; returns and swaps are open for {RETURN_DAYS} days.")


def do_ask_memory(qa, question):
    """One retry: if the model's query fails, it sees the error and writes a corrected one."""
    try:
        out = qa.invoke({"query": question})
    except Exception as e:  # noqa: BLE001 - a bad model-written query must not stop the chat
        try:
            out = qa.invoke({"query": f"{question}\n(The last query failed with: {str(e)[:200]}. "
                                      "Write a corrected query.)"})
        except Exception as e2:  # noqa: BLE001
            return f"query failed: {type(e2).__name__}: {str(e2)[:200]}"
    rows = out["intermediate_steps"][1]["context"] if len(out["intermediate_steps"]) > 1 else []
    return f"answer: {out['result']}\nrows: {rows}"


# ---------------------------------------------------------------- the tools
def make_tools(customer_id: int, qa_llm):
    """Tools for one customer. customer_id comes from the login, never from the model."""
    g = write_graph(customer_id)
    rg = read_graph(graph_name(customer_id))
    cat = read_graph(CATALOG)
    qa = FalkorDBQAChain.from_llm(
        qa_llm, graph=ReadOnlyFalkorDBGraph(graph_name(customer_id), host=HOST, port=PORT, **READER),
        cypher_prompt=CYPHER_PROMPT, allow_dangerous_requests=True, return_intermediate_steps=True)

    def guarded(runtime, quote, write, person=None, new_name=None, value=None):
        reason = check_write(g, last_human(runtime), quote, person, new_name, value)
        return f"not saved: {reason}" if reason else write()

    @tool
    def save_size(person: str, size: Size, quote: str, runtime: ToolRuntime) -> str:
        """Save the clothing size a person wears now. person is "me" for the customer, or a
        person's first name. Call it directly: people from earlier chats are already saved, and
        it says if the person is unknown. quote: the customer's exact words that state it."""
        return guarded(runtime, quote, lambda: do_save_size(g, person, size, now_ms()), person=person, value=size)

    @tool
    def save_family(name: str, role: Role, quote: str, runtime: ToolRuntime) -> str:
        """Save a person in the customer's life: their first name and role. quote: the exact words."""
        return guarded(runtime, quote, lambda: do_save_family(g, name, role, now_ms()), new_name=name, value=role)

    @tool
    def like_style(style: Style, quote: str, runtime: ToolRuntime) -> str:
        """Save a style the customer likes in general. Standing preferences only: not a
        one-off need for a single event. quote: the exact words."""
        return guarded(runtime, quote, lambda: do_like_style(g, style, now_ms()), value=style)

    @tool
    def forget_style(style: Style, quote: str, runtime: ToolRuntime) -> str:
        """The customer no longer likes a style. The fact is ended and kept as history. quote: the exact words."""
        return guarded(runtime, quote, lambda: do_forget_style(g, style, now_ms()), value=style)

    @tool
    def mark_gift(item: str, person: str, quote: str, runtime: ToolRuntime) -> str:
        """The customer says an item they ordered was a gift for someone: save it. item: the
        item's name in their words, e.g. "denim jacket". person: a known person. quote: the exact words."""
        return guarded(runtime, quote, lambda: do_mark_gift(g, item, person, now_ms()), person=person)

    @tool
    def my_orders() -> str:
        """The customer's orders: items, the size bought, order and return dates (epoch ms)."""
        return str(do_my_orders(rg))

    @tool
    def swap_options(item: str) -> str:
        """The customer wants to swap or exchange a gift they bought. item: its name in their words,
        e.g. "jacket". Returns who it was for, their size now, stock in that size, and the return window."""
        return do_swap_options(rg, cat, item, now_ms())

    @tool
    def ask_memory(question: str) -> str:
        """Answer an open question about the customer's people, gifts, returns or sizes with a
        read-only query. Not for swaps or exchanges: use swap_options, which also checks stock
        and the return window. Returns the answer and the rows it read."""
        return do_ask_memory(qa, question)

    return [save_size, save_family, like_style, forget_style, mark_gift], [my_orders, swap_options, ask_memory]
