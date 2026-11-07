# Agent memory at scale with LangChain and FalkorDB

The code from the webinar "How to Build Agent Memory at Scale with LangChain". A store assistant
remembers each customer across chats: sizes, family, which order was a gift for whom, and the
styles they like. One FalkorDB graph per customer, one shared catalog graph.

## Start

```bash
git clone https://github.com/zhang-liz/langchain-memory-at-scale && cd langchain-memory-at-scale
cp .env.example .env          # set OPENAI_API_KEY for the live steps
docker compose up -d          # FalkorDB 6.0.4 with two logins (users.acl)
uv sync
uv run verify.py              # checks the setup and loads the demo data
```

Then run the beats from the webinar, one at a time:

```bash
uv run python stage.py prep       # reset Alice, chat 1 (5 facts), the restart thread
uv run python stage.py restart    # a new process reads the chat back
uv run python stage.py chat2      # update and delete: old facts get an end date
uv run python stage.py swap       # two reads: Alice's graph, then the catalog
uv run python stage.py unknown    # a read with no rows: "I don't know"
uv run python stage.py bob        # same question, Bob's graph, Bob's answer
uv run python stage.py open       # ask_memory: the model writes the Cypher
uv run python stage.py evals --break
uv run python stage.py behavior   # 5 checks on the agent's replies
```

## What is where

| File | What it shows |
|---|---|
| `steps/agent.py` | `create_agent` with `FalkorDBSaver`, middleware, and `build_agent(customer_id)`: the login picks the graph, the model never sees it |
| `steps/memory.py` | The write tools (add, update, delete as an end date, no change), `check_write`, the read tools, `ask_memory` on a read-only graph |
| `steps/store.py` | Graph names, the two logins, loading and resetting a customer |
| `steps/6_evals.py` | Memory evals as Cypher checks, and the real `CREATE` bug that breaks one |
| `steps/7_behavior_evals.py` | Behavior checks on the agent's replies; also a LangSmith experiment when `LANGSMITH_API_KEY` is set |
| `steps/5_multi_agent.py` | A supervisor that writes and a returns subagent that only reads (no model needed) |
| `steps/4b_shared_leak.py` | One shared graph, one forgotten `WHERE` (no model needed) |
| `steps/0_naive.py` | The same assistant with no memory tools |
| `scripts_load_all.py` | Many customer graphs: `--graphs 2000` on a laptop |
| `tests/` | Unit checks for the tools (no model) and for the stage runner |

Model cost: only `0_naive.py`, `agent_live.py`, `7_behavior_evals.py`, `stage.py` and
`tests/test_stage.py` call the model. `steps/budget.py` stops every run at $2 in total
(a ledger file, `.ledger.json`, with prices set high on purpose).

## Problems

| You see | Fix |
|---|---|
| `NOAUTH` or `WRONGPASS` | `.env` passwords must match `users.acl`; then `docker compose up -d --force-recreate` |
| `no permissions to run the 'info' command` | The reader line in `users.acl` needs `+info` |
| `Unknown function 'datetime'` | FalkorDB 6.0.4 has no `datetime()`. The demo stores epoch ms from Python |
| Port 6379 in use | Stop the other Redis or FalkorDB container, or change the port in `docker-compose.yml` and `.env` |
| `hard stop: ... spent` | The $2 ledger is used up. Delete `.ledger.json` only if you mean to spend more |

## Cloud machine

For a server you can reach from outside: write a `users.cloud.acl` with your own passwords, set
the same passwords in `.env`, start with `ACL_FILE=users.cloud.acl docker compose up -d`, and
allow only your own IP on ports 6379 and 3000.

Build notes and checked facts: `PROTOTYPE_NOTES.md`.
