# Agent memory at scale with LangChain and FalkorDB

Companion repo for the webinar "How to Build Agent Memory at Scale with LangChain".
One LangChain agent, a networking assistant with many users, fixed in the three places
agent memory breaks:

1. **What to write.** The chat goes to the checkpointer. Only lasting facts go to the
   graph, through a typed tool, with MERGE and end dates.
2. **Make the next run read it.** A new thread answers by query, not by guess, from the
   right user's graph. The app picks the graph from the login. The model never does.
3. **Protect what matters.** Exact Cypher checks after every write, behavior tests for
   the agent, and a write tool that cannot change the agent's rules.

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), Docker. An OpenAI API
key only for the two live steps. No cloud account.

## Start here

```bash
docker run -d --name falkordb -p 6379:6379 -p 3000:3000 falkordb/falkordb:6.0.4
uv sync
cp .env.example .env          # set OPENAI_API_KEY for the live steps
uv run python verify.py       # every line must say OK
```

Read `steps/memory.py` first. It is about 40 lines: the `remember` tool (the write
policy) and the `intro_path` tool (a fixed 3-hop query), both built from one user id.

## The steps

Run each from the `steps/` folder: `cd steps && uv run python <file>`.

| Part | File | What it shows | Model calls |
|---|---|---|---|
| 1 Write | `1_threads.py write`, then `1_threads.py read` | `FalkorDBSaver`: the thread survives a process restart | none |
| 1 Write, 2 Read | `2_3_facts_recall.py` | MERGE, the duplicate-edge fix, a job change with an end date, 3-hop recall | none |
| 2 Read | `4_every_user.py` | A shared graph leaks with one missing filter; one graph per user does not | none |
| 2 Read | `5_multi_agent.py` | A supervisor and a subagent share one user's graph and nobody else's | none |
| 3 Protect | `6_evals.py` | Four Cypher checks pass, and fail when the graph is broken on purpose | none |
| all | `agent_live.py` | The full agent with a real model: write, intro, open question, "I don't know", a rule-change request | about 16 |
| 3 Protect | `7_behavior_evals.py` | Behavior tests; uploads to LangSmith if `LANGSMITH_API_KEY` is set | about 9 |

The live steps stop after 25 model calls (`MAX_CALLS` in `agent_live.py`).

The scale test (10,000 user graphs in one instance, timed) lives in
[agent-memory-bench](https://github.com/zhang-liz/agent-memory-bench) as `amb tenants`; see the webinar for the numbers.

## The read-only login for model-written Cypher

`agent_live.py` gives `FalkorDBQAChain` a login that can only read one user's graph:

```bash
docker exec falkordb redis-cli ACL SETUSER ro_alice on '>pw' '~user_alice' \
  +GRAPH.RO_QUERY +PING +INFO +GRAPH.LIST
```

`steps/ro_graph.py` is a small `FalkorDBGraph` subclass for that login. It sends only
`GRAPH.RO_QUERY`, and it names each result column. The stock class returns bare rows
such as `[[1]]`, and the QA chain's answer step then replies "I don't know".

## Troubleshooting

| Error | Fix |
|---|---|
| `ConnectionError: Error 61 connecting to localhost:6379` | FalkorDB is not running. Run the `docker run` line above. |
| `ValueError: Could not refresh schema` | The login cannot run `GRAPH.QUERY`. Use `ReadOnlyFalkorDBGraph` from `steps/ro_graph.py`. |
| `ResponseError: Query timed out` | The default query timeout is 1000 ms. Narrow the query (start from a named node), or raise it: `GRAPH.CONFIG SET TIMEOUT 5000`. |
| A query returns exactly 10,000 rows | That is the server's result cap (`RESULTSET_SIZE`). Page with `SKIP` and `LIMIT`. |
| `AssertionError: user ids: letters and digits only` | Graph names are built from the user id. Use ids with no hyphens. |
| `RuntimeError: hard stop: model call budget used up` | The 25-call limit worked. Raise `MAX_CALLS` if you mean to. |
