"""Build webinar-local.ipynb from webinar.ipynb: the same notebook, on a free local model.

    python3 scripts/make_local.py        # then: python3 scripts/toc.py webinar-local.ipynb

Every edit finds its place by text, never by cell number, and must match exactly once, so a change to
webinar.ipynb that moves a cell still builds; a change that removes the text stops the script with the
text it could not find. The changes:

- title cell: the local model, no model key needed; "model key" becomes a model running on this machine
- setup cell: the local server settings (base URL, a placeholder key, MODEL = LOCAL_MODEL or qwen3.5:9b)
- reads: fixed read tools read_facts(person, fact, when) and my_gifts(which) in place of ask_memory;
  Turn has no model; the local PROMPT (steps/agent_local.py)
- the approval lesson: a question no fixed read covers
- money: no dollar lines; the cost lesson shows tokens and seconds
- embeddings: an embedding model on this machine (LOCAL_EMBED_MODEL); none set: those cells print the skip line
"""

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
nb = json.loads((ROOT / "webinar.ipynb").read_text())
cells = nb["cells"]


def src(c):
    return "".join(c["source"])


def put(c, text):
    c["source"] = text.splitlines(keepends=True)


def find(text):
    """The one cell that holds this text."""
    hits = [c for c in cells if text in src(c)]
    assert len(hits) == 1, f"{len(hits)} cells hold {text[:80]!r}"
    return hits[0]


def sub(old, new, count=1):
    """Replace text in the one cell that holds it (count: how many times it must occur there)."""
    c = find(old)
    assert src(c).count(old) == count, (old[:80], src(c).count(old))
    put(c, src(c).replace(old, new))


def resub(pattern, new, expect):
    """A regex replace across all cells; it must match `expect` times in all."""
    n = 0
    for c in cells:
        text, k = re.subn(pattern, new, src(c))
        if k:
            put(c, text)
            n += k
    assert n == expect, (pattern, n)


_ids = {c.get("id") for c in cells}


def new_cell(kind, text, like):
    """A new cell, its id made from its neighbour's."""
    c = {"cell_type": kind, "id": "", "metadata": {}, "source": []}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    n = 1
    while f"{like.get('id', 'cell')}-local{n}" in _ids:
        n += 1
    c["id"] = f"{like.get('id', 'cell')}-local{n}"
    _ids.add(c["id"])
    put(c, text)
    return c


def replace_cells(first, last, new):
    """Replace the cells from the one holding `first` to the one holding `last` with new [(kind, text)]."""
    i, j = cells.index(find(first)), cells.index(find(last))
    assert i <= j
    cells[i:j + 1] = [new_cell(k, t, cells[i]) for k, t in new]


# ---------------------------------------------------------------- title and setup
sub("# Memory for long-running agents you can trust\n",
    "# Memory for long-running agents you can trust: on a local model\n\n"
    "This copy of the webinar notebook runs on a free model, on your own machine. The agent writes no query.\n"
    "Its read tools run fixed queries held in the code, and the model only fills in the values, picked from\n"
    "short lists. A small model picks from a list well.\n\n"
    "The model is `qwen3.5:9b`. To use another model you pulled, set `LOCAL_MODEL` in `.env`.\n")
sub("No model key? The notebook still runs. See the README.",
    "No local model running? The notebook still runs: a scripted model stands in. See the README.")
sub('load_dotenv()                    # settings come from .env, with local defaults\n',
    'load_dotenv()                    # settings come from .env, with local defaults\n'
    'os.environ["OPENAI_BASE_URL"] = os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1")   # Ollama, on this machine\n'
    'os.environ["OPENAI_API_KEY"] = "ollama"                      # Ollama takes any key\n'
    'os.environ["MODEL"] = os.getenv("LOCAL_MODEL", "qwen3.5:9b")   # the Ollama tag; not pulled: the scripted model runs\n')
sub("import llm                       # the model client, with a hard money stop",
    "import llm                       # the model client")

# ---------------------------------------------------------------- the read-only login, the prompt, Turn
sub("The app writes with its own login. Queries that the model writes use a second login.",
    "The app writes with its own login. The agent's read tools use a second login.")
sub("- any other question about people, gifts, returns or sizes: ask_memory, with the question as it is\n"
    "If my_orders cannot answer, call ask_memory before you answer.\n",
    "- gifts they bought, returned gifts, and the size now of the person a gift was for: my_gifts\n"
    "- sizes, styles or family, now or before: read_facts. person: the name or role they asked about, as\n"
    "  they said it (\"Jessica\", \"sister\"), \"me\" for the customer, or \"everyone\" only for all their people.\n"
    "  when: \"history\" if they ask about before or a change, else \"now\"\n")
sub("\n    model: object      # the model client, for ask_memory", "")
resub(r"(Turn\([^\n]*?), (?:agent\.model|None)\)", r"\1)", expect=6)   # Turn has no model field

# ---------------------------------------------------------------- the read tools: fixed reads in place of ask_memory
sub("The three read tools. They use the read-only login. `read_rows` runs one read-only query and keeps it in\n"
    "a log, so you can print what a tool read. `my_orders` is one query.",
    "The four read tools. They use the read-only login. Each one runs a fixed query held in the code. The model\n"
    "picks the tool and fills in the values, from short lists where it can. It writes no query.\n"
    "`read_rows` runs one read-only query and keeps it in a log, so you can print what a tool read. `my_orders`\n"
    "is one query.")
replace_cells("`ask_memory` lets the model write its own read-only query.", "def ask_memory(turn, question: str)", [
    ("markdown",
     "The fixed queries for facts. The filter on `current` is in the query, so no read can leave it out:\n"
     "`when` = \"now\" reads only the facts true now, and \"history\" adds the ended ones, with their end dates.\n"
     "`PEOPLE` finds who the read is about: the customer (\"me\"), \"everyone\", a first name, or a role such as \"sister\"."),
    ("code", '''Fact = Literal["size", "style", "family"]  # what a fixed read can ask about
When = Literal["now", "history"]  # now: only the facts true now. history: the ended ones too, with dates
Gifts = Literal["all", "returned", "not returned"]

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
           r.quote AS quote ORDER BY person, now DESC, since_at DESC"""}'''),
    ("markdown",
     "`read_facts` runs the queries above with the values the model gave. `memory.who` turns \"my sister\" into\n"
     "\"sister\" and \"chloe\" into \"Chloe\". `memory.facts_text` writes each row as one short line: now or before,\n"
     "the dates, and the customer's words. `my_gifts` runs one more fixed query, held in `steps/memory.py`."),
    ("code", '''def my_gifts(turn, which: Gifts) -> str:
    """The gifts the customer bought: the item, who it was for, returned or not, and that person's
    size now. which: "returned", "not returned", or "all"."""
    return memory.do_my_gifts(turn.reader, which)


def read_facts(turn, person: str, fact: Fact, when: When) -> str:
    """Read saved facts. person: the name or role the customer asked about, as they said it ("Jessica",
    "sister"), even if it is not a known person; "me" for the customer; "everyone" only for all their people.
    fact: size, style (the customer's own) or family. when: "now" for the facts true now,
    "history" for the ended ones too, with dates. Says so when nothing is saved."""
    rows = memory.fixed_read(turn.reader, READ_FACTS[fact], {"person": memory.who(person), "when": when})
    return memory.facts_text(person, fact, when, rows)'''),
])
sub("All eight tools, as the model can call them.", "All nine tools, as the model can call them.")
sub("READ_TOOLS = [my_orders, swap_options, ask_memory]", "READ_TOOLS = [my_orders, swap_options, my_gifts, read_facts]")
sub("`spec` is what the model reads about a tool: the name, the text, and the allowed values.",
    "`spec` is what the model reads about a tool: the name, the text, and the allowed values. A read tool has\n"
    "lists too: `read_facts` takes a kind of fact and a time from a list.")
sub("for tool in (save_size, like_style):", "for tool in (save_size, like_style, read_facts):")

# ---------------------------------------------------------------- the chat printer: a local model has no spend limit
sub('''        if str(error).startswith("hard stop"):  # the spend limit in steps/budget.py: a second run stops the same way
            print(f"The model was not called. The spend limit is reached ({error}).\\n"
                  "To go on, raise LIMIT_USD in steps/budget.py or delete the ledger file.")
        else:
            print(f"The model did not answer ({type(error).__name__}). Run the cell again.")''',
    '''        print(f"The model did not answer ({type(error).__name__}). Run the cell again.")''')

# ---------------------------------------------------------------- lessons: tools named, tokens and seconds in place of dollars
sub("- `SPENT_BEFORE`: the ledger total now.\n", "")
sub('''import budget                        # the hard dollar stop and its ledger

SPENT_BEFORE = budget.spent()        # the ledger total when the lessons start
''', "")
sub('''same meaning get close numbers. This cell sets up that call, with the same dollar stop as the chat model. The
ledger charges it at the chat price ceiling in `budget.py`, so a cost line says "at most". A vector index''',
    '''same meaning get close numbers. This cell sets up that call, to an embedding model on this machine: set
`LOCAL_EMBED_MODEL` in `.env` to one you pulled. With none set, the cells that need it print the skip line.
A vector index''')
sub('EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")',
    'EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "")      # an embedding model pulled on this machine')
sub('SKIPPED = "(skipped: this cell needs a model key)"', 'SKIPPED = "(skipped: this cell needs a model on this machine)"')
EMBEDS = ("embed(", "by_meaning(", "index_quotes(", "search_copy", "examples_catalog", "policy_catalog")
gated = 0
for c in cells:
    if c["cell_type"] == "code" and "if llm.no_model():" in src(c) and any(e in src(c) for e in EMBEDS):
        put(c, src(c).replace("if llm.no_model():", "if llm.no_model() or not EMBED_MODEL:"))
        gated += 1
assert gated == 9, gated     # the cells that call the embedding model
sub('''    budget.check()
    out = OpenAI(timeout=90, max_retries=2).embeddings.create(model=EMBED_MODEL, input=texts)
    budget.charge(out.usage.prompt_tokens, 0)       # at the chat price ceiling in budget.py: an upper bound
''', '''    out = OpenAI(timeout=600, max_retries=2).embeddings.create(model=EMBED_MODEL, input=texts)
''')
sub('''else:
    with lesson_copy(emma, "user_c1_later") as later:''', '''else:
    started = time.time()
    with lesson_copy(emma, "user_c1_later") as later:''')
sub('''    print(f"the lessons of this run so far: at most ${budget.spent() - SPENT_BEFORE:.4f}, "
          f"at the price ceiling in budget.py")''', '''    print(f"this lesson: {time.time() - started:.0f} s on this machine")''')
sub("    before = budget.spent()\n", "    started = time.time()\n")
sub('''    print(f"this cell: at most ${budget.spent() - before:.5f}, at the price ceiling in budget.py")''',
    '''    print(f"this cell: {time.time() - started:.0f} s on this machine")''')
sub('''[("ask_memory", '{"question": "What size does Chloe wear now?"}')]''',
    '''[("read_facts", '{"person": "Chloe", "fact": "size", "when": "now"}')]''')
sub("so the other lessons keep the agent's eight tools.", "so the other lessons keep the agent's nine tools.")
sub("also gives the ten tools to the model", "also gives the eleven tools to the model")
sub("# the eight tools and the two new ones", "# the nine tools and the two new ones")
sub('"ask_memory with the question as it is")', '"read_facts everyone size now")')

# ---------------------------------------------------------------- the approval lesson: the special case
sub("| | A person approves a query the model wrote | Who checks a query before it runs? | to write the query | |",
    "| | A person approves a query the model wrote | Who checks a query for a question no tool covers? | to write the query | |")
sub('''Emma asks a question no fixed tool covers, so her agent writes its own read query.

`ask_memory` lets the model write a read query. `memory.run_model_query` sits between the model and the
database: it checks the text of the query, then runs it with the read-only login. The check asks that:''',
    '''Emma asks a question no fixed read was written for: who in her family wears the same size as she does.
Every read so far ran a fixed query from the code. For a question outside them, the model can write its own
read query, and a person approves it before it runs.

`memory.write_query` asks the model for one read-only query. `memory.run_model_query` sits between the model
and the database: it checks the text of the query, then runs it with the read-only login. The check asks that:''')
sub('''A person can approve the query too, before it runs: set `ASK = True`. With no model key, a fixed query stands
in for the model's.''', '''Set `ASK = True` to approve each query by hand. With no model running, a fixed query stands in for the model's.''')
sub('''question = "What size does my sister wear now?"
cypher = ("MATCH (:Person {me:true})-[:FAMILY {current:true, role:'sister'}]->(p:Person)"
          "-[:WEARS_SIZE {current:true}]->(z:Size) RETURN p.name AS person, z.name AS size")''',
    '''question = "Who in my family wears the same size as me?"
cypher = ("MATCH (me:Person {me:true})-[:WEARS_SIZE {current:true}]->(z:Size)<-[:WEARS_SIZE {current:true}]-(p:Person), "
          "(me)-[:FAMILY {current:true}]->(p) RETURN p.name AS person, z.name AS size")''')
sub('''**Use it when** the model writes a query for a question outside the fixed tools: a person checks it before it
runs. It costs a person's time per query.''',
    '''**Use it when** a question falls outside the fixed reads: the check and a person look at the model's query
before it runs. It costs one more model call and a person's time per query. For a question that comes back
often, add a fixed read.''')

# ---------------------------------------------------------------- the cost lesson: tokens and seconds
sub("| | What a run costs | What did the model calls of this run cost? | for the table per call | |",
    "| | What a run costs | How many tokens and seconds does a turn take? | yes | |")
sub('''Every turn of Emma's agent calls the model, and you must know what that costs.
Every model call goes through one client with a dollar stop. After each reply, `steps/budget.py` adds the cost
to a ledger file. The ledger keeps one number: the total across runs. The lessons read that number when they started,
so the first line shows what the lessons of this run cost. The prices in the file are a ceiling, so each line says
"at most": the real cost is lower.

In the output, look for what the lessons of this run cost, then one row per model call of the turn.''',
    '''Every turn of Emma's agent calls the model, and you must know what that costs. The model runs on your own
machine, so a call is free: what it costs is tokens and seconds. Each reply reports its tokens, and the cell
times each call.

In the output, look for one row per model call of the turn: its tokens and its seconds.''')
cells.remove(find("print(f\"the lessons of this run: at most ${budget.spent() - SPENT_BEFORE:.4f} | \""))
sub('''For one row per call, wrap the client and note the tokens each reply reports. One question, asked of Emma's
agent on a copy of her graph. `ask_memory` makes a second model call to write the query, so a turn has two or
more rows. The cost column uses the price ceiling in `budget.py`. This cell calls the model.''',
    '''For one row per call, wrap the client and note the tokens each reply reports and the seconds it took. One
question, asked of Emma's agent on a copy of her graph. The model picks a read tool and fills its values, then
writes the reply, so a turn has two or more rows. This cell calls the model.''')
sub('''    def create(self, **kw):
        out = self.inner.create(**kw)
        tokens_in, tokens_out = out.usage.prompt_tokens, out.usage.completion_tokens
        calls.append({"call": len(calls) + 1, "tokens in": tokens_in, "tokens out": tokens_out,
                      "at most $": round(tokens_in / 1e6 * budget.IN_PER_M
                                         + tokens_out / 1e6 * budget.OUT_PER_M, 6)})
        return out''', '''    def create(self, **kw):
        started = time.time()
        out = self.inner.create(**kw)
        calls.append({"call": len(calls) + 1, "tokens in": out.usage.prompt_tokens,
                      "tokens out": out.usage.completion_tokens, "seconds": round(time.time() - started, 1)})
        return out''')
sub('''    """The model client, plus a note of the tokens of each call."""''',
    '''    """The model client, plus a note of the tokens and the seconds of each call."""''')
sub('''        print(f"this turn: at most ${sum(c['at most $'] for c in calls):.6f}, "
              f"at the price ceiling in budget.py")''',
    '''        print(f"this turn: {sum(c['tokens in'] + c['tokens out'] for c in calls)} tokens, "
              f"{sum(c['seconds'] for c in calls):.1f} s on this machine")''')
sub('''**Use it when** you need to know what a turn costs before you scale it. It costs nothing extra: each reply
already holds its token counts.''', '''**Use it when** you need to know how long a turn takes, and how many tokens it uses, before you scale it. It
costs nothing extra: each reply already holds its token counts.''')

# ---------------------------------------------------------------- what to take home
sub("- Check every save in code: the customer's own words, one fact per call, no card numbers and no email\n",
    "- Read with fixed queries held in the code: the model picks the tool and fills the values from short lists.\n"
    "- Check every save in code: the customer's own words, one fact per call, no card numbers and no email\n")

# ---------------------------------------------------------------- no key: the model runs on this machine
sub("| Section | Lesson | The question it answers | Model key | Start here |",
    "| Section | Lesson | The question it answers | Local model | Start here |")
sub('''With no model key, a lesson marked "yes" prints a skip line. A lesson marked "for ..." runs with no key; the
key adds the part it names.''', '''With no model running, a lesson marked "yes" prints a skip line. A lesson marked "for ..." runs with no
model; the model adds the part it names.''')
resub(r"\bWith no model key\b", "With no model running", expect=2)
resub(r"\bWith a model key\b", "With a model running", expect=3)
sub("so the lesson needs no model key", "so the lesson needs no model")
sub("the model then gets the ten tools", "the model then gets the eleven tools")

# ---------------------------------------------------------------- nothing of the OpenAI copy is left
everything = "\n".join(src(c) for c in cells)
for gone in ("ask_memory", "budget.", "SPENT_BEFORE", "at most $", "price ceiling", "dollar", "money stop",
             "model key", "ten tools", "eight tools"):
    assert gone not in everything, gone
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
(ROOT / "webinar-local.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"webinar-local.ipynb: {len(cells)} cells")
