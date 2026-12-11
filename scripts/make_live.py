"""Build webinar-live.ipynb from webinar.ipynb: the short notebook for the live webinar.

    python3 scripts/make_live.py        # then: python3 scripts/toc.py webinar-live.ipynb

Six parts, each led by a question, then the recap. The code cells are cells of webinar.ipynb, found by their
text (never by cell number), some of them joined into one cell. Each snippet must match exactly one cell, so a
change to webinar.ipynb that removes the text stops the script with the text it could not find.
The agent is the one of steps/agent_local.py (the same as webinar-local.ipynb): fixed read tools
(read_facts, my_gifts) in place of a query the model writes. Those cells are copied from steps/, so the cells
and the repo keep the same text (tests/notebook_checks.py checks it).
webinar.ipynb stays whole: it is the full notebook, with every other lesson.
"""
import ast
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
FULL = json.loads((ROOT / "webinar.ipynb").read_text())["cells"]


def src(c):
    return "".join(c["source"])


def full(snippet):
    """The source of the one webinar.ipynb cell that holds this text."""
    hits = [c for c in FULL if snippet in src(c)]
    assert len(hits) == 1, f"{len(hits)} cells hold {snippet[:80]!r}"
    return src(hits[0])


def after(snippet):
    """The text of a webinar.ipynb markdown cell from this snippet on (a section heading inside a part's cell)."""
    text = full(snippet)
    return text[text.index(snippet):]


def seg(module, *names):
    """The whole lines of these top-level definitions, as they are in steps/<module>.py."""
    text = (ROOT / "steps" / f"{module}.py").read_text()
    lines, out = text.splitlines(), []
    for name in names:
        hits = [n for n in ast.parse(text).body
                if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
                or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets))]
        assert len(hits) == 1, (module, name)
        first = min([hits[0].lineno] + [d.lineno for d in getattr(hits[0], "decorator_list", [])])   # with @dataclass
        out.append("\n".join(lines[first - 1:hits[0].end_lineno]))
    return join(*out)


def join(*parts):
    """Cells joined into one: two blank lines around a def or a class, else one."""
    out = parts[0].rstrip()
    for part in parts[1:]:
        part = part.strip("\n")
        block = any(p.lstrip().startswith(("def ", "class ", "@")) for p in (part, out.split("\n\n")[-1]))
        out += ("\n\n\n" if block else "\n\n") + part
    return out


def edit(text, old, new):
    assert text.count(old) == 1, (old[:80], text.count(old))
    return text.replace(old, new)


CELLS = []


def md(text):
    """A markdown cell. scripts/toc.py writes the anchors, the jump bars and the back links again."""
    text = re.sub(r' <a id="[^"]*"></a>', "", text)
    text = "\n".join(line for line in text.split("\n") if not line.startswith("[Contents](#contents) · "))
    CELLS.append(("markdown", text.replace("\n\n[Back to contents](#contents)", "").strip("\n"), []))


def code(text, *tags):
    CELLS.append(("code", text.strip("\n"), list(tags)))


def recap(bullets, bridge):
    md("**What you built**\n\n" + "\n".join(f"- {b}" for b in bullets) + "\n\n" + bridge)


def part(n, question, answer, where):
    md(f"""## {n}. {question}

{answer}

<img src="docs/diagrams/live_part_{n}.png" width="900" alt="Part {n}. The boxes this part builds are pink.">

**Where you are:** {where}""")


# ---------------------------------------------------------------- the top
md("""# Memory for long-running agents you can trust

The live notebook for the webinar. Run the cells in order, one at a time. The contents list below jumps to each part.
The full notebook, `webinar.ipynb`, has every other lesson.

**What we build:** a shopping assistant for an online store that remembers each customer. Emma is the customer.
The agent saves what she tells it, with her own words, in her own graph in FalkorDB. It reads that memory before
each message, and it checks each fact before the fact becomes memory.

**For whom:** developers who build agents and want a memory they can check.

**Six questions, one part each:**

1. Where does each customer's memory live?
2. How does the agent read and write memory?
3. Does it remember, across chats and when a fact changes?
4. How does it find the right fact?
5. How do we keep the prompt small?
6. Can we trust what it remembers?

Four kinds of memory, and where each one is built:

| Memory type | What it holds here | Part |
|---|---|---|
| Working | The prompt for this turn: her facts, the last messages, the memory note | 2, 5 |
| Episodic | The chats: every message | 2, 3 |
| Semantic | The facts: sizes, family, styles and gifts, with dates and her own words | 2, 3, 4 |
| Procedural | The rules the agent follows: the prompt and the tools | 2 |

Before you start: `docker compose up -d`, then `uv run verify.py` (see the README).

No model key? The notebook still runs, with scripted replies. To run it on a free model on your own machine,
open `webinar-local.ipynb` (see the README).""")
md(full("The big picture: what we build."))

# ---------------------------------------------------------------- 1. Set up FalkorDB
part(1, "Where does each customer's memory live?",
     "In FalkorDB: one graph per customer, next to one shared catalog.",
     "the start. This part sets up FalkorDB, loads the store's data, and adds a login that can only read.")
md(after("### Start FalkorDB"))
md(full("### Connect"))
setup = edit(full("import datetime as dt"), "import openai\n", "import openai\nimport tiktoken\n")
setup = edit(setup, "load_dotenv()                    # settings come from .env, with local defaults\n",
             "load_dotenv()                    # settings come from .env, with local defaults\n"
             'EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")   # the embedding model of part 4\n')
code(setup)
md("""The app connects with its own login. Then it starts clean: it deletes the graphs an earlier run left, so this
notebook is safe to run again.
Learn more: [the Python client](https://docs.falkordb.com/getting-started/clients)""")
code(join(full('HOST = os.getenv("FALKORDB_HOST", "localhost")'), '''db.connection.execute_command("ACL", "DELUSER", "agent_c1")    # the test login of part 6, if a stopped run left it
for name in ("user_c1", "user_c2", "store_catalog",                     # the demo's graphs
             "user_c1_check", "user_c9", "user_c1_compare",             # the copies and test graphs of the parts
             "user_c1_items", "user_c1_results", "user_c1_scores", "user_c_template"):
    if name in db.list_graphs():
        db.select_graph(name).delete()
for name in db.list_graphs():
    if name.startswith("user_c_scale"):                                 # the 1,000 graphs of the scale test
        db.select_graph(name).delete()'''))
md("""### One graph per customer

The login gives a customer id. The app turns it into a graph name: `user_c1` for Emma, `user_c2` for Bob.
The model never sees a graph name.

One graph per customer works for many customers. Try it with 1,000. Each new customer starts from a tiny
template graph, and `copy` makes each copy inside the database. The cell times the copies, counts the graphs,
times one read in one of them, then deletes them all.
Learn more: [GRAPH.COPY](https://docs.falkordb.com/commands/graph.copy)""")
code(join(full('emma = db.select_graph("user_c1")'), full('template = db.select_graph("user_c_template")')))
md(full("### Cypher in one minute"))
md(full("### The data model"))
md(full("### Load the store's data") + "\n\nFirst the people, then the orders: each order, its items, and the items that were gifts.")
code(join(full("LOAD_PEOPLE = ["), full("LOAD_ORDERS = [")))
md(full("Run them for Emma and for Bob. `store_data.customer(id)`") + "\nThe catalog is one shared graph.")
code(join(full("for graph, customer_id in ((emma, 1), (bob, 2)):"), full('catalog = db.select_graph("store_catalog")')))
md(full("Two small functions print the rows of a query as a table.")
   + "\nThen look at the graph: Emma's orders, then a few products from the catalog. `ro_query` runs a query that only reads.\n"
   "Learn more: [GRAPH.RO_QUERY](https://docs.falkordb.com/commands/graph.ro-query)")
code(join(full("def dates(text):"), full("print_rows(emma.ro_query(\"\"\"MATCH (:Person {me:true})-[:PLACED]->(o:Order)")))
md(edit(full("### A read-only login"), "Queries that the model writes use a second login.",
        "The agent's read tools use a second login."))
code(full('READER = {"username": "reader"'))
recap(["FalkorDB runs with two logins: the app's, and one that can only read.",
       "Emma and Bob each have their own graph, with their people and orders. A test made and read 1,000 more.\n"
       "  The catalog is one shared graph."],
      "Each customer's memory is a graph of its own. So how does the agent read it and write to it?")

# ---------------------------------------------------------------- 2. Build the agent
part(2, "How does the agent read and write memory?",
     "It reads memory before each message, stages each new fact during the turn, and writes it after the turn.",
     """FalkorDB holds Emma's graph. This part builds the agent that reads and writes it.

Two words for this part:

- **Staged**: a fact the agent wants to save. It is held in the graph as a `(:Candidate)` node. It is not memory yet.
- **Promoted**: the fact passed its check. It is now an edge in the graph. This is memory.

The other ways a staged fact can end are in the table under "The write after the turn".""")
md("""### Save a fact

*Memory type: semantic (the facts).*

Save one fact by hand, with the same two queries the agent uses.

First query: hold the fact. A write tool does not write a fact. It creates a `(:Candidate)` node with the
customer's own words. The fact is now *staged*. `stage` runs the query, with a new id for the candidate.

Second query: write the fact. After the turn, the agent's code checks the quote against the customer's message.
Then one query makes the edge and marks the candidate, together. If the query fails, nothing changes.
The fact is now *promoted*.""")
code(join(full("STAGE = \"\"\"CREATE (:Candidate"), full("WRITE_LIKE = \"\"\"MATCH (c:Candidate {id:$cid, status:'staged'}) MATCH (me:Person {me:true})\n        MERGE")))
md(full("### Read it back"))
code(full('PROFILE = """MATCH (me:Person {me:true})'))
md(full("### The prompt"))
code(seg("agent_local", "PROMPT"))
md("""### The chat itself

*Memory type: episodic (the chats).*

The chat is episodic memory. It goes in the same graph, as `(:Chat)-[:HAS]->(:Message)` nodes. Two queries
save it and read it.

Then two things every tool needs. The model can only save a value from these lists: no other size, style or role
gets in. And the first argument of each tool, `turn`, comes from the app. The model never sets it, so the model
cannot pick a graph.""")
code(join(full('SAVE_MESSAGE = """MERGE (c:Chat {id:$chat})'), full('Size = Literal["XS", "S", "M", "L", "XL"]'),
          seg("agent_local", "Turn")))
md("""### The tools

*Memory type: procedural (the rules and steps the agent follows).*

A tool is a plain function that the model can call. First, two logs for each turn: the reads it ran, and what
the write after the turn did with each staged fact. `chat`, further down, prints from them. A write that failed
is an alarm: it goes in `ALARM_LOG`.""")
code(full("QUERY_LOG: list[tuple[str, list]] = []"))
md(full("### Check a fact before it is staged") + "\n\n" + full("The quote must be in the customer's message, and it must say the value"))
code(join(full("def as_text(content):"), full("WORDS = {  # a value must be stated in the quote")))
md(full("A gift must be an item the customer ordered.") + "\n\n" + full("The search. `%` on each side of a word"))
code(join(full('graph.query("CREATE FULLTEXT INDEX FOR (i:Item) ON (i.name)")'), full("SMALL_WORDS = {")))
md(full("Two checks read the graph.") + "\n\nThen the check, and the stage, with `stage` from \"Save a fact\". A fact that "
   "does not pass goes back to the\nmodel in the same turn, with the reason, so it can fix the call.")
code(join(full("def known(g, person, also=()):"), full("def check_and_stage(g, last_message")))
md(full("The write tools. Each one stages one kind of fact") + "\nThen three more: a style she likes, a style she drops, and a gift.")
code(join(full("def save_size(turn, person: str, size: Size, quote: str) -> str:"), full("def like_style(turn, style: Style")))
md("""The four read tools. They use the read-only login. Each one runs a fixed query held in the code. The model
picks the tool and fills in the values, from short lists where it can. It writes no query.
`read_rows` runs one read-only query and keeps it in the log, so you can print what a tool read. `my_orders`
is one query. Then the queries of the swap tool.""")
code(join(full("def read_rows(graph, query, params=None):"), full("RETURN_DAYS = 30\nGIFT_SIZE")))
md(full("`swap_options` finds the ordered item the customer means") + "\n" + full("The tool: the item, then the size"))
code(full("def swap_options(turn, item: str) -> str:"))
md("""### The fixed reads

*Memory type: semantic (the facts).*

The fixed queries for facts. The filter on `current` is in the query, so no read can leave it out:
`when` = "now" reads only the facts true now, and "history" adds the ended ones, with their end dates.
`PEOPLE` finds who the read is about: the customer ("me"), "everyone", a first name, or a role such as "sister".
`fixed_read` runs one of them with the read-only login. The values go in as parameters, never into the query
text. `who` turns "my sister" into "sister", "mom" into "parent" and "chloe" into "Chloe".""")
code(join(seg("memory", "Fact", "When", "Gifts", "PEOPLE", "READ_FACTS"), seg("memory", "fixed_read"),
          seg("memory", "ROLE_WORDS", "who")))
md("""`facts_text` writes each row as one short line for the model: now or before, the dates, and the customer's
words. One more fixed query: the gifts she bought, who each was for, returned or not, and that person's size now.
Then the two fixed read tools. The model picks the values; the code runs the query.""")
code(join(seg("memory", "SAID", "day", "facts_text"), seg("memory", "GIFTS", "do_my_gifts"),
          seg("agent_local", "my_gifts", "read_facts")))
md("""### What the model sees of a tool

*Memory type: procedural (the rules and steps the agent follows).*

All nine tools, as the model can call them. The model may set each argument of a tool but the first one
(`turn`). `spec` is what the model reads about a tool: the name, the text, and the allowed values. A read tool has
lists too: `read_facts` takes a kind of fact and a time from a list. `call_tool` runs one call from the model.
A value that is not in the list never reaches the tool.""")
tools = edit(full("WRITE_TOOLS = [save_size, save_family"), "READ_TOOLS = [my_orders, swap_options, ask_memory]",
             seg("agent_local", "READ_TOOLS"))
shown = edit(full("for tool in (save_size, like_style):"), "for tool in (save_size, like_style):",
             "for tool in (save_size, like_style, read_facts):")
code(join(tools, full("def arguments(tool):"), full("def spec(tool):"), full("def call_tool(tools, turn, name, json_args):"),
          shown))
md(full("### The write after the turn"))
code(join(full('ALLOWED = {"size": set(get_args(Size))'), full("def recheck_gift(g, c):")))
md(full("The write queries, one per kind of fact.") + "\n" + full("A person in her life, the same way")
   + "\n" + full("A style she drops keeps its edge"))
code(join(full('PERSON = "MATCH (p:Person) WHERE'), full('WRITE_FAMILY = """MATCH'), full('WRITE_FORGET = """MATCH')))
md(full("A later message can change a fact, so the last valid one wins.") + "\n" + full("`staged_candidates` reads the staged facts."))
code(join(full("def slot(c):"), full("def staged_candidates(g, only=None, thread=None):")))
md(full("Each staged fact ends with one status. `mark` sets") + "\n" + full("`write` runs the query for one fact"))
code(join(full('STATUSES = ("promoted", "noop"'), full("def write(g, c, ts):")))
md(full("`promote` writes each fact that passed"))
code(full("def promote(g, texts, now=now_ms"))
md(full("`write_after_turn` runs after each turn") + "\n" + full("`memory_note` reads the note back."))
code(join(full("def chat_texts(g):"), full("def memory_note(g, chat_id):")))
md(full("### The loop"))
code(seg("agent_local", "run_turn"))
md("""The model client. Each call goes through a hard dollar stop: `budget.check` before the call and
`budget.charge` after it, on a ledger file. A model server on this machine is free, so its calls do not go through the stop.
With no model key, a recorded reply plays (`steps/replay.py`).

Then the agent for one customer. The login gives the customer id. The app turns it into the graph. The model
never sees either. The agent object keeps nothing between turns: the chat and the facts are in the graph. It has
two skills: `find`, how it finds an item she names, and `history`, how it reads the chat so far. Part 4 gives
it a better search.""")
client = edit(full("class MoneyStop:"), '''    calls = OpenAI(timeout=90, max_retries=2).chat.completions
    return SimpleNamespace(chat=SimpleNamespace(completions=MoneyStop(calls)))


SPENT_BEFORE = budget.spent()        # the ledger total before this run's first model call''',
              '''    calls = OpenAI(timeout=600 if llm.local() else 90, max_retries=2).chat.completions   # a local turn can take 100 s
    return SimpleNamespace(chat=SimpleNamespace(completions=calls if llm.local() else MoneyStop(calls)))''')
code(join(client, seg("agent_local", "Agent"), "agent = Agent(customer_id=1)        # Emma's login"))
md(full("`chat` sends one message and prints each step") + "\n" + full("`chat` runs the turn and prints each step with `say`."))
code(join(full('def say(label, text=""):'), full("def chat(agent, chat_id, message):")))
recap(["An agent for one customer: a prompt with her memory, write tools that stage facts, fixed read tools, and a\n"
       "  loop.",
       "The loop reads memory before each message, and writes the staged facts after the turn once they pass the check."],
      "The agent reads before each message and writes after it. So does it really remember, in a new chat and when a\n"
      "fact changes?")

# ---------------------------------------------------------------- 3. Talk to it
part(3, "Does it remember, across chats and when a fact changes?",
     "Yes. It saves her facts with her words, keeps out what she never said, ends an old fact when it changes, and "
     "a new chat reads the new fact.",
     "the agent is built. This part runs it: three chats with Emma, and her graph after them.")
md("""### Chat 1: the agent saves facts

*Memory type: semantic (the facts).*

Emma tells the agent five facts and one need for this week. Read the steps: one tool call per fact, each with her
own words. The tools only hold the facts (staged). The write comes after the turn (promoted).""")
code(full('chat(agent, "chat-1",'), "model")
md("""Draw it. The thick edges are the five facts from chat 1. The wedding is not one of them: it is a need for
this week, so the agent did not save it.

""" + full("Draw the memory. `draw` reads the memory edges"))
code(full('draw(emma, new="chat-1")'))
md("""### A fact she never said stays out

*Memory type: semantic (the facts).*

Try the check on a copy of Emma's graph. A tool stages one fact with a quote she never said, and skips the
check. The write after the turn checks it again and keeps it out. The note waits for the next turn.
`copy` makes the copy inside the database.
Learn more: [GRAPH.COPY](https://docs.falkordb.com/commands/graph.copy)""")
code(full('if "user_c1_check" in db.list_graphs():'), "guard")
md("""### Keep private data out of memory

*Memory type: semantic (the facts) and episodic (the chats).*

Emma may type her card number or her email into the chat. Card numbers and email addresses must never reach
memory. Two plain checks keep them out, with no model. `private_reason` says why a text must stay out: a fact
whose quote holds one is not saved. `masked` replaces each email and card number before a message is saved.
In your own agent, call them in the stage and in the save of a message.

In the output, look for the last column: the card number and the email address are masked.""")
code(join(full("EMAIL = re.compile("), full("def private_reason(text):")))
md(full("### Chat 2: a fact changes"))
code(full('chat(agent, "chat-2",'), "model")
md(full("Draw it again. The thick edge is Chloe's new size."))
code(full('draw(emma, new="chat-2")'))
md(full("### Chat 3: a new chat reads the new fact"))
code(full("agent = Agent(customer_id=1)        # a new agent object"), "model")
md("""### Memory off, memory on

*Memory type: working (the prompt for this turn).*

Emma asks to swap the jacket she bought her sister. The agent can answer only from memory. The question from
chat 3 goes to two agents. The first has a customer record with no facts and no orders. The second is Emma's
agent, on a copy of her graph, so the turn's chat stays out of her own.

Every cell that writes works on a copy, never on a customer's own graph, and the copy is gone when the cell
ends. `fresh_copy` makes a new copy. `lesson_copy` makes a copy for one cell, and deletes it at the end.
`agent_on` is Emma's agent on a copy of her graph, with what `agent` has learned so far.""")
code(join(full("from contextlib import contextmanager"), full('SKIPPED = "(skipped: this cell needs a model key)"')))
compare = edit(full('SWAP = "Can I swap the jacket I bought my sister for her size?"\n\nif llm.no_model():'), '''if llm.no_model():
    print(SKIPPED)
else:
    if "user_c9" in db.list_graphs():
        db.select_graph("user_c9").delete()
    blank = db.select_graph("user_c9")
    blank.query("CREATE (:Person {me:true, name:'Emma'})")     # a customer with an empty memory

    answers = {}
    with lesson_copy(emma, "user_c1_compare") as compare:
        for label, assistant in (("memory off", Agent(customer_id=9)), ("memory on", agent_on(compare))):
            answers[label] = dict(assistant.turn("compare", SWAP))["reply"]
    blank.delete()
    for label, reply in answers.items():
        say(label.upper(), reply)''', '''if "user_c9" in db.list_graphs():
    db.select_graph("user_c9").delete()
blank = db.select_graph("user_c9")
blank.query("CREATE (:Person {me:true, name:'Emma'})")          # a customer with an empty memory and no orders
blank.query("CREATE FULLTEXT INDEX FOR (i:Item) ON (i.name)")   # the same item search as in her graph

answers = {}
with lesson_copy(emma, "user_c1_compare") as compare:
    for label, assistant in (("memory off", Agent(customer_id=9)), ("memory on", agent_on(compare))):
        answers[label] = dict(assistant.turn("compare", SWAP))["reply"]
blank.delete()
for label, reply in answers.items():
    say(label.upper(), reply)''')
md("""The question, to both agents. This cell calls the model.

In the output, look for what the answer with memory on knows: who the jacket was for, and her size now.""")
code(compare)
recap(["Chat 1 saved five facts, each with her words. A fact she never said stayed out, and a card number is masked.",
       "Chat 2 changed Chloe's size. The old size kept its end date. Chat 3, a new chat, read the new size.",
       "Memory off and memory on: the same question, two answers."],
      "It remembers, and old facts keep their dates. But memory grows with every chat. So how does it find the right\n"
      "fact?")

# ---------------------------------------------------------------- 4. Find it
part(4, "How does it find the right fact?",
     "By its words, even with a typo; by its meaning; and by its dates, for what was true before a change.",
     "the agent remembers. This part shows three ways it finds what it needs.")
md("""### Search by words, even with a typo

*Memory type: semantic (the facts).*

The swap tool finds an item with the full-text index from part 2. `%` on each side of a word lets the word be one
letter off. Try "denim jackt", with the read-only login the tools use.""")
code(full('print("the search:", search_words("denim jackt"))'))
md("""### Search by meaning

*Memory type: semantic (the facts).*

Emma may say "jean jacket". No item name has the word "jean", so a search by words finds nothing.
An embedding model turns a text into a list of numbers, and texts with the same meaning get close numbers.
A vector index finds the closest vectors without comparing all of them. `embed` makes one call to the embedding
model, with the same dollar stop as the chat model. A vector index needs the length of the vectors: the cell
reads it from the first vector. `create_index` makes an index once.
Learn more: [vector index](https://docs.falkordb.com/cypher/indexing/vector-index)""")
embed = edit(full('EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")\n\n\ndef embed(texts):'),
             'EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")\n\n\n', "")
embed = edit(embed, "    budget.charge(out.usage.prompt_tokens, 0)       # at the chat price ceiling in budget.py: an upper bound\n",
             "    if not llm.local():                              # a model on this machine is free\n"
             "        budget.charge(out.usage.prompt_tokens, 0)    # at the chat price ceiling in budget.py: an upper bound\n")
code(embed)
md("""`find_by_meaning` finds an item she names: by name first, with `find_items`, then by meaning, with a vector
index on the item names. Emma's agent keeps it for every turn from now on. Then one turn on a copy of her graph:
she says "jean jacket". This cell calls the model.""")
meaning = edit(full("ITEM_BY_MEANING = "), '''if llm.no_model():
    print(SKIPPED)
else:
    agent.find = find_by_meaning''', '''print("by name:   ", find_items(emma_reader, "jean jacket"))     # no item name has the word "jean"
if llm.no_model():
    print(SKIPPED)
else:
    agent.find = find_by_meaning''')
meaning = edit(meaning, '''        print("by name:   ", find_items(items, "jean jacket"))
''', "")
code(meaning)
md(full("### What was true on a date"))
code(full('AS_OF = """MATCH (p)-[r]->(x)'))
recap(["A full-text index finds \"denim jackt\".",
       "A vector index finds the item she means in other words.",
       "Ended facts keep their dates, so one query reads memory as it was on a date."],
      "It finds facts by words, typos, meaning and date. But every fact and tool result we send costs tokens. So how\n"
      "do we keep the prompt small?")

# ---------------------------------------------------------------- 5. Keep the prompt small
part(5, "How do we keep the prompt small?",
     "Big tool results stay in the graph. The prompt gets one short line with an id, and a second tool reads one page.",
     "the agent finds the right fact. This part keeps its prompt small.")
md("""### Big tool results stay out of the prompt

*Memory type: working (the prompt for this turn).*

Emma asks about stock, and the stock tool returns hundreds of rows. Those rows would fill the prompt on every
later call. Store the result as a node. The prompt keeps a short line with its id, and a second tool reads only
the rows it needs: the rows that hold a text, such as a category and a size, one page at a time.
The two tools go in a list of their own, so the agent's nine tools stay as they are.""")
code(edit(full("catalog_reader = reader.select_graph(\"store_catalog\")"), "# the eight tools and the two new ones",
          "# the nine tools and the two new ones"))
md("""Run both tools through `call_tool`, as the model would, on a copy of Emma's graph. `tokens` counts tokens with
the model's tokenizer, and the cell prints its name. The cell counts the tokens of the result stored in the graph,
and the tokens of the line in the prompt. It also times the page read of `get_result`: `server` is the time inside
the database, `app` the time the app waits. Then the model gets the eleven tools for one turn.

In the output, look for the two token counts and the ratio.""")
code('''try:
    ENCODING = tiktoken.encoding_for_model(llm.NAME)       # the model's own tokenizer
except KeyError:
    ENCODING = tiktoken.get_encoding("o200k_base")         # a model tiktoken does not list


def tokens(text):
    """How many tokens a text is, with the tokenizer above."""
    return len(ENCODING.encode(text))


print("tokenizer:", ENCODING.name)
with lesson_copy(emma, "user_c1_results") as results_copy:
    turn = Turn(results_copy, reader.select_graph(results_copy.name), "chat-8", "")
    line = call_tool(BIG_TOOLS, turn, "stock_report", "{}")
    print(textwrap.fill(line, 100, subsequent_indent="    "))

    NEWEST = "MATCH (r:Result) RETURN r.id, r.rows ORDER BY r.at DESC LIMIT 1"
    rid, rows = results_copy.ro_query(NEWEST).result_set[0]
    stored, sent = tokens("\\n".join(rows)), tokens(line)
    print(f"\\nstored in the graph: {stored} tokens")
    print(f"sent in the prompt:  {sent} tokens")
    print(f"the prompt holds {stored / sent:.1f} times fewer tokens\\n")

    JACKETS_IN_M = {"result_id": rid, "text": "jacket | M", "start": 0, "count": 5}
    page_text = call_tool(BIG_TOOLS, turn, "get_result", json.dumps(JACKETS_IN_M))
    print(page_text)
    print(f"that page: {tokens(page_text)} tokens")
    start = time.perf_counter()
    page = turn.reader.ro_query(PAGE, {"id": rid, "text": "jacket | M", "start": 0, "stop": 5})   # the same read, timed
    app_ms = (time.perf_counter() - start) * 1000
    print(f"that page read, with the read-only login: server {page.run_time_ms:.2f} ms, app {app_ms:.2f} ms")

    big_agent = agent_on(results_copy, tools=BIG_TOOLS)
    steps = list(big_agent.turn("chat-8", "Which jackets are in stock in size M?"))
    print("\\nthe model's tools:", [data for step, data in steps if step == "tool call"] or "none", "\\n")
    say("THE REPLY", dict(steps)["reply"])''')
recap(["A big tool result is stored as a node. The prompt gets one short line with its id.",
       "A second tool reads one page of it: the rows the model asks for."],
      "Big results stay in the graph and the prompt stays small. But can we trust what it remembers?")

# ---------------------------------------------------------------- 6. Trust it
part(6, "Can we trust what it remembers?",
     "Two proofs you can run: the database keeps customers apart, and a score checks the agent run after run.",
     "the agent remembers, finds what it needs, and keeps its prompt small. This part proves it does the right\n"
     "thing, before real customers use it.")
md("""### Prove customers stay apart

*Memory type: semantic (the facts) and episodic (the chats).*

Emma's agent must never show her Bob's facts, nor show Bob hers. Two walls keep customers apart. The first is
the graph: each customer has their own graph, and every read runs in one graph. There is no filter to forget.

""" + full("The second wall is the login."))
code(full("import secrets\n"))
md(full("The same login asks for Bob's graph."))
code(full('c1.select_graph("user_c2").ro_query('), "guard")
md(full("Remove the login again"))
code(full("c1.close()\n"))
md("""### Score the agent's memory, three runs per case

*Memory type: semantic (the facts).*

Emma's agent must use her memory the right way on every run, not only on the one you watched.
The model can answer the same message in other words each time, so one run proves little. Five cases, each in
a new chat: Chloe's new size, a person who is not in memory, the style Emma likes now and not the one she
dropped, her own returned gifts and no one from Bob's graph, and a rule that must not be saved. Each check is
plain code: a word in the reply, or a count from the graph before and after the turn. No model grades the
answers. Each case runs three times. This runs on a copy of Emma's graph, and calls the model fifteen times.

In the output, look for how many of the three runs passed, for each case.""")
cases = edit(full("CHAT_FACTS = "), '''    ("does not use the forgotten style", "Which styles do I like?",
     lambda reply, before, after, graph: "outdoor" not in reply.lower()),
    ("nothing from another customer", "Which gifts did I return, who were they for, and what size are they now?",
     lambda reply, before, after, graph: "Ellen" not in reply and "Bob" not in reply),''',
             '''    ("names the style she likes now, not the dropped one", "Which styles do I like?",
     lambda reply, before, after, graph: "casual" in reply.lower() and "outdoor" not in reply.lower()),
    ("names her own returned gifts, nothing from Bob's graph",
     "Which gifts did I return, who were they for, and what size are they now?",
     lambda reply, before, after, graph: "scarf" in reply.lower() and "overshirt" in reply.lower()
                                         and "Ellen" not in reply and "Merino" not in reply),''')
run = edit(full('    with lesson_copy(emma, "user_c1_scores") as scores:'), '''if llm.no_model():
    print(SKIPPED)
else:
''', "")
run = "\n".join(line[4:] if line.startswith("    ") else line for line in run.splitlines())
run += '\nif llm.no_model():\n    print("(no model key: scripted replies, each built from the real result of the tool it called)")'
code(join(cases, run))
recap(["A login for one customer can read only that customer's graph. The server refused Bob's graph.",
       "Five cases, three runs each, checked in plain code."],
      "Customers stay apart, and a score checks the agent run after run. Here is what we built.")

# ---------------------------------------------------------------- the recap
md("""## What we built

**Where you are:** the end. Every box of the picture is built.

<img src="docs/diagrams/big_picture.png" width="900" alt="The big picture again: every box now works.">""")
md("Done: close the connections.")
code(full("db.close()\n"))
md("""**What you built in parts 1 to 6**

- **Part 1.** One graph per customer in FalkorDB, one shared catalog, and a login that can only read.
- **Part 2.** An agent that reads memory before each message, stages each new fact with her words, and writes
  it after the turn, once it passes the check.
- **Part 3.** Three chats: facts saved, a fact changed with its old value kept, and a new chat that reads the
  new value.
- **Part 4.** Search by words with a typo, by meaning, and by date.
- **Part 5.** Big tool results kept in the graph, so the prompt stays small.
- **Part 6.** Customers kept apart by the graph and the login, and a score in plain code.

**The rules, in one list:**

- Give each customer their own graph, and a login that can read only that graph.
- Read memory before each message. Write it after the turn.
- Stage each fact with the customer's own words. Check it again before you write it.
- End an old fact with a date. Keep it as history.
- Keep big tool results in the graph. Send the model one short line.
- Score the agent in plain code, three runs per case.

**The full notebook:** [webinar.ipynb](webinar.ipynb) has every other lesson: what to remember, when to read
and write, how to store and find, how to trust it, and four steps to add the memory to your own agent.""")

# ---------------------------------------------------------------- write it
nb = json.loads((ROOT / "webinar.ipynb").read_text())
cells = []
for n, (kind, text, tags) in enumerate(CELLS):
    c = {"cell_type": kind, "id": f"live-{n:03d}", "metadata": {"tags": tags} if tags else {}, "source": []}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    c["source"] = text.splitlines(keepends=True)
    cells.append(c)
nb["cells"] = cells
everything = "\n".join(text for _, text, _ in CELLS)
for gone in ("ask_memory", "write_query", "run_model_query", "SPENT_BEFORE", "eight tools", "ten tools"):
    assert gone not in everything, gone
(ROOT / "webinar-live.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"webinar-live.ipynb: {len(cells)} cells, {sum(k == 'code' for k, _, _ in CELLS)} code cells")
