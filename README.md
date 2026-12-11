# Memory for long-running agents you can trust, on FalkorDB

[![checks](https://github.com/zhang-liz/agent-memory-you-can-trust/actions/workflows/checks.yml/badge.svg)](https://github.com/zhang-liz/agent-memory-you-can-trust/actions/workflows/checks.yml)

The code from the webinar "How to Build Memory for Long-Running Agents You Can Trust". A store assistant
remembers each customer across chats: sizes, family, which order was a gift for whom, and the
styles they like. One FalkorDB graph per customer, one shared catalog graph.

## Start

You need Docker, [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 for you), and a key for
OpenAI or any OpenAI-compatible endpoint (set `OPENAI_BASE_URL`) for the live steps only. The setup check
and the tests need no key.

```bash
git clone https://github.com/zhang-liz/agent-memory-you-can-trust && cd agent-memory-you-can-trust
cp .env.example .env          # set OPENAI_API_KEY for the live steps
docker compose up -d          # FalkorDB 6.2.1 with two logins (users.acl)
uv sync
uv run verify.py              # checks the setup and loads the demo data
```

Then open the live notebook from the webinar and run the cells in order, one at a time:

```bash
uv run --group notebook jupyter lab webinar-live.ipynb
```

`webinar-live.ipynb` is the live notebook: six parts, each led by one question. Where does each customer's
memory live? How does the agent read and write memory? Does it remember, across chats and when a fact changes?
How does it find the right fact? How do we keep the prompt small? Can we trust what it remembers? Each part
opens with its picture, a bar of links to every other part and a "where you are" line, and ends with a recap and
the question of the next part. Its agent reads memory with fixed read tools (`read_facts`, `my_gifts`), the same
agent as `webinar-local.ipynb`.

`webinar.ipynb` is the full notebook, with every lesson:

```bash
uv run --group notebook jupyter lab webinar.ipynb
```

Each chat prints its steps in order: what the agent reads from memory before the message, each tool
call and its result, the reply, and what is written to memory after the turn. After each change the
notebook draws the customer's graph, so you see the new facts and the ended ones.

The notebook runs with no key. The three `chat(...)` cells call the model when `.env` has a key. With no
key, a scripted model runs in the same agent: chat 1, chat 2 and the swap in chat 3 make their tool
calls through the same tools and the same write path.

The full notebook has eight parts. It opens with a short overview and the big picture of
what we build. Each part opens with that picture, its own boxes in pink, a bar of links to every other part,
and a "where you are" line; it ends with a short recap. Parts 1 to 3 build the agent and run it: set up
FalkorDB (connect, one graph per customer, Cypher in one minute, the data model, the store's data, the
read-only login), build the agent (save a fact, read it back, the prompt, the stored chat, the tools, the
loop), and use the memory (chats that write facts, and chats that read them). Parts 4 to 7 add one technique
per lesson: what to remember, when to read and write, how to store and find, and how to trust it. Part 8
lists what to take to your own agent. A short last section links to the FalkorDB guides for Graphiti and Mem0.

Or run the same beats in the terminal:

```bash
uv run python stage.py prep       # reset Emma, chat 1 (5 facts), the restart thread
uv run python stage.py restart    # a new process reads the chat back
uv run python stage.py chat2      # update and delete: old facts get an end date
uv run python stage.py swap       # two reads: Emma's graph, then the catalog
uv run python stage.py unknown    # a read with no rows: "I don't know"
uv run python stage.py bob        # Bob's returned gifts: his graph, his answer
uv run python stage.py open       # Chloe's size now and before: the model writes the Cypher
uv run python stage.py promote    # no model: a bad family call is staged, promote rejects it with its reason
uv run python stage.py evals --break
uv run python stage.py behavior   # 5 checks on the agent's replies
```

Each beat prints what the promote step kept or refused after the turn. Here promote runs after
every turn (`memory.write_after_turn`), for that chat's candidates only. A queue or cron job runs it for the whole
customer, one promote per customer at a time, and picks up what other chats left staged.

### Run it free on your laptop

`webinar-local.ipynb` is the same notebook on a free model on your own machine, with no key. Its agent
writes no query: it picks a read tool and fills in the values from short lists. The model is
`qwen3.5:9b`, and it needs about 8 GB of free memory.

```bash
# install Ollama from https://ollama.com, then:
ollama pull qwen3.5:9b
ollama pull nomic-embed-text      # the embedding model of the search lessons
uv run --group notebook jupyter lab webinar-local.ipynb
```

To use another model you pulled, set `LOCAL_MODEL` in `.env`. The search lessons use the embedding model
`nomic-embed-text`; to use another one you pulled, set `LOCAL_EMBED_MODEL`. Not pulled: those cells print a
skip line. Calls to a model on this machine spend no money, so they skip the dollar stop in
`steps/budget.py`. The stage beats run on the local model too:

```bash
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama MODEL=qwen3.5:9b AGENT=local uv run python stage.py open
```

## What is where

| File | What it shows |
|---|---|
| `webinar-live.ipynb` | The live notebook from the webinar: six parts, each led by a question, about 50 code cells. Built from `webinar.ipynb` by `scripts/make_live.py`, with the agent of `steps/agent_local.py`. Checked by `tests/test_notebook_live.py` |
| `webinar.ipynb` | The full notebook, with every lesson. The code is in the cells: FalkorDB client calls and Cypher, then the agent itself in plain Python (the prompt, the tools, the checks, the write after a turn, the loop). No agent framework. From `steps/` it uses only the picture, the demo data, the model settings, the no-key replay and the ledger of the dollar stop |
| `steps/replay.py` | The model's stand-in when there is no model key: a scripted model, in the real agent, makes chat 1 and chat 2's saves through the real tools and write path. It also plays both sides of the lessons that run one message without and with a memory, and a summary, each marked as scripted. `uv run python steps/replay.py chat-2` puts Emma's graph where it is after chat 2 |
| `webinar-local.ipynb` | The same notebook for a free local model: fixed read tools (`read_facts`, `my_gifts`) in place of `ask_memory`. Checked by `tests/test_notebook_local.py` |
| `steps/agent_local.py` | The agent of `webinar-local.ipynb`: the same write tools and loop as `steps/agent.py`, and read tools that run fixed queries from `steps/memory.py` (`READ_FACTS`, `GIFTS`); the model fills only the values |
| `steps/agent.py` | The same agent as the notebook cells, for the tests and the scripts: the prompt, eight tools as plain functions, and one loop that reads memory before a message and writes it after the turn. The login picks the graph, the model never sees it |
| `steps/llm.py` | The model client: one setting (`MODEL`), a hard dollar stop on each call (none for a model on this machine, which is free) |
| `steps/show.py` | Display code for the notebook: `draw`, the picture of a customer's memory. The tables and the printed steps of a chat are code in the cells |
| `steps/memory.py` | The same code as the notebook cells (a test keeps the two the same text), for the scripts and the tests. `check_and_stage` checks the quote, then stages a candidate; `promote` writes each fact with one query (add, update, delete as an end date, no change); the stored chat; the reads; `run_model_query` checks a query the model wrote (the `current` filter, labels and edge types from the schema) and runs it with the read-only login |
| `steps/store.py` | Graph names, the two logins, loading and resetting a customer, and the full-text index on item names that `find_items` searches |
| `steps/store_data.py` | The store's data: the catalog, four hand-made customers, and generated ones |
| `steps/budget.py` | The hard dollar stop: a ledger file (`.ledger.json`) and the price ceiling |
| `steps/agent_live.py`, `steps/1_threads.py` | The live agent on Emma's graph, beat by beat, and the restart beat (a new process reads the chat back) |
| `stage.py` | The stage runner: one beat per command (see above) |
| `verify.py` | Checks the setup and loads the demo data |
| `scripts_make_store.py`, `scripts_load_store.py` | Make the store data, then load the catalog and customers 1 to 4 |
| `scripts/make_local.py` | Builds `webinar-local.ipynb` from `webinar.ipynb` |
| `scripts/make_live.py` | Builds `webinar-live.ipynb` from `webinar.ipynb`; then run `python3 scripts/toc.py webinar-live.ipynb` |
| `scripts/toc.py` | Writes the contents cell at the top of a notebook, the jump bar under each part's heading and the link back at its end; run it after a heading changes |
| `scripts/make_diagrams.py` | Makes the big picture and the picture of each part in `docs/diagrams/` (SVG, and PNG with `uv run --no-project --with resvg-py python scripts/make_diagrams.py`) |
| `docker-compose.yml`, `users.acl` | FalkorDB 6.2.1 with two logins: the app's and the read-only one |
| `docs/diagrams/` | The pictures in the notebook: `big_picture` at the top, `part_1` to `part_8` at the start of each part of `webinar.ipynb`, `live_part_1` to `live_part_6` for `webinar-live.ipynb` |
| `steps/6_evals.py` | Memory evals as Cypher checks, and the real `CREATE` bug that breaks one |
| `steps/7_behavior_evals.py` | Behavior checks on the agent's replies |
| `steps/5_multi_agent.py` | Only the supervisor stages; promote is the one writer; the returns subagent only reads (no model needed) |
| `steps/4b_shared_leak.py` | One shared graph, one forgotten `WHERE` (no model needed) |
| `steps/0_naive.py` | The same assistant with no memory tools |
| `scripts_load_all.py` | Many customer graphs: `--graphs 2000` on a laptop |
| `examples/minimal_memory_agent.py` | The four steps of part 8 in one file of plain Python (openai and falkordb only), with the notebook's queries. With no key it runs the tool calls a model would make. Checked by `tests/test_example.py` |
| `tests/` | Unit checks for the tools, no model: `uv run python tests/test_tools.py`. `uv run --group notebook python tests/test_notebook.py` runs the notebook with no model (it resets Emma's and Bob's graphs). `tests/test_stage.py` runs the stage beats and calls the model |
| `experiments/` | Off stage: the same chats on a key-value store, and the fair result (`RESULTS.md`) |

Model cost: only `0_naive.py`, `agent_live.py`, `7_behavior_evals.py`, `stage.py`,
`tests/test_stage.py` and the notebook's model cells (when `.env` has a key) call the model. `steps/budget.py` stops every run at $5 in total
(a ledger file, `.ledger.json`, with prices set high on purpose).

## Use this in your app

Five things carry over to any agent, whatever it sells:

| Take this | Where it is here |
|---|---|
| Typed write tools: the model picks from fixed lists (sizes, roles, styles), so it can only save what you can query | `Size`, `Role` and `Style` in `steps/memory.py`; `save_size` and the other write tools in `steps/agent.py` |
| Stage, then promote: the quote is checked before the fact is staged and again at promote; one query writes each fact, keeps the quote, and reports what the database did | `check_and_stage`, `promote` and `WRITE` in `steps/memory.py` |
| End dates, not overwrites: an update or a delete sets `current=false` and `until`, so the history stays. "Forget" ends a fact; a real erase also deletes the Candidate nodes, the edge quotes and the chat thread (`GRAPH.DELETE` does all of it for one customer) | `WRITE` in `steps/memory.py` |
| One graph per customer: the app picks the name from the login, the model never sees it | `graph_name` in `steps/store.py`, `build_agent` in `steps/agent.py` |
| Exact tests on the graph's state: each check is a Cypher count, 0 is a pass | `CHECKS` in `steps/6_evals.py` |

What this demo leaves out, and you need before production:

- A way for the customer to see what is remembered, to correct it, and to turn memory off.
- An expiry rule for old facts, staged facts and stored chats. Here nothing expires.
- A filter for sensitive data. Quotes and chats are stored word for word.
- The checks before a save prove that the words were said. What the words mean is still the model's call ("I don't like formal" has the word "formal" in it).
- `since` and `until` are the times the customer told us. If you also need the time a fact became true in the world, add a second pair of dates.

## Why a graph and not the LangGraph Store?

We tested it (`experiments/`). Same chats, same order data, a Store with an embedding index and
langmem's memory tools. On this demo's questions the Store did as well as the graph: the swap,
the forgotten style, the returned gifts. It kept no history: asked what size Chloe wore before,
it said "M", because the update overwrote "S". End dates fix that on either backend.

So the method above matters more than the backend. The graph adds three things here: exact
state checks as Cypher counts, `ask_memory` for questions no tool was written for, and one
graph per customer, 100,000+ in one instance, so a query the model writes can only see that
customer. For notes and preferences, the Store is a fine choice.

## Problems

| You see | Fix |
|---|---|
| `NOAUTH` or `WRONGPASS` | `.env` passwords must match `users.acl`; then `docker compose up -d --force-recreate` |
| `no permissions to run the 'info' command` | The reader line in `users.acl` needs `+info` |
| `Unknown function 'datetime'` | FalkorDB 6.2.1 has no `datetime()`. The demo stores epoch ms from Python |
| Port 6379 in use | Stop the other Redis or FalkorDB container, or change the port in `docker-compose.yml` and `.env` |
| `hard stop: ... spent` | The $5 ledger is used up. Delete `.ledger.json` only if you mean to spend more |

## Cloud machine

For a server you can reach from outside: write a `users.cloud.acl` with your own passwords, set
the same passwords in `.env`, start with `ACL_FILE=users.cloud.acl docker compose up -d`, and
allow only your own IP on ports 6379 and 3000.

The FalkorDB docs add these for production:

- Make an admin user and an app user of your own, then turn the `default` user off (`ACL SETUSER default off`). Keep password hashes in the ACL file, and `chmod 600` it.
- Set `TIMEOUT_MAX`, `TIMEOUT_DEFAULT` and `QUERY_MEM_CAPACITY` (in `FALKORDB_ARGS`) to cap any query, and most of all a query that a model wrote. The demo passes a 1 second timeout with each model-written query.
- Add `--appendonly yes --appendfsync everysec` to `REDIS_ARGS`, so a crash keeps the last writes. On a database that already has data, turn it on with `CONFIG SET appendonly yes` first: a restart with the flag and no append file starts empty.

Build notes and checked facts: `PROTOTYPE_NOTES.md`.

## Contributing and license

Issues and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately ([SECURITY.md](SECURITY.md)).
MIT license ([LICENSE](LICENSE)).
