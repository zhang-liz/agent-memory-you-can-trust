# Prototype notes (2026-11-06)

Working notes for the webinar repo. Versions: FalkorDB 6.0.4, langchain 1.4.9, langgraph 1.2.20,
langchain-falkordb 0.2.0, falkordb-py 1.8.1, Python 3.12. No LLM yet (no API key on this machine).

| Step | File | Result |
|---|---|---|
| 1 threads | steps/1_threads.py | FalkorDBSaver with create_agent: thread survives a process restart. Works on LangChain 1.x. |
| 2 facts | steps/memory.py, steps/2_3_facts_recall.py | MERGE keeps one node. Bug found: CREATE made a duplicate KNOWS edge on a repeated fact; fixed by matching the edge first. Job change sets `until`, history kept. |
| 3 recall | steps/2_3_facts_recall.py | 3-hop intro path ~1.2-1.4 ms on a tiny graph (one run, not a benchmark). |
| 4 leak + per user | steps/4_every_user.py | Shared graph: forgetting the user_id filter returns Bob's fact. user_alice graph: no filter, no leak. |
| ACL | redis-cli | `~user_alice +GRAPH.RO_QUERY` login: reads own graph, write refused, other graph refused. |
| QA chain read-only | steps/ro_graph.py | Stock FalkorDBGraph fails under a read-only login (schema refresh sends GRAPH.QUERY). 4-line subclass using ro_query works and refuses writes. Suggest a `read_only=True` option upstream. |

Not done: anything that needs an LLM (agent tool calls, FalkorDBQAChain answers).

## Multi-agent check (2026-11-06, `steps/5_multi_agent.py`, fake models, no cost)
A supervisor (`create_agent` + FalkorDBSaver on `user_<uid>`) calls an intro subagent as a tool. Both get tools from `make_tools(uid)`.
The subagent wrote 2 facts; the supervisor's `intro_path` read them back: `["Ravi","Mei","GraphCo"]`.
Another user's graph (`user_bobtest`) was unchanged. Wiring check only; model behavior not tested.

## Memory evals as Cypher checks (2026-11-06, `steps/6_evals.py`, no LLM)
After a job change and a repeated fact, 4 checks pass: one current job per person, old job kept with an end date, no duplicate edges, no fact from another user.
Negative test: a raw duplicate KNOWS edge and a bad second current job make the checks fail (counts go above 0).

## Measured 2026-11-06 (afternoon)
- Demo graph `user_liz` (fake names): 19,440 nodes, 117,622 edges. Whole network as text: 1,376,762 tokens (o200k). Intro answer: 88 tokens, 8–9 ms (`scripts_measure_demo.py`, `results_demo_measure.json`).
- Merge failure is real: "Itziar Romano lives in Lisbon" attached to both people with that name.
- Live agent (`steps/agent_live.py`, gpt-5.4-mini, 16 calls): 5/5 pass after the ro_graph column fix. Behavior evals (`steps/7_behavior_evals.py`, 9 calls): 4/4.
- Found: RESULTSET_SIZE caps results at 10,000 rows silently; stock FalkorDBGraph.query returns bare rows so the QA chain answers "I don't know" ([[1]]); default query TIMEOUT is 1000 ms (a broad 2-hop scan timed out).
- Clean 10,000-graph run (amb tenants, 6.0.4, 3 runs, nothing else running): read p50 0.49–0.64 ms, p99 1.2–2.1; with 8 writers p50 0.90–1.14; delete p50 0.16–0.34 ms; 291 KB/graph, 2.84 GB. File: ~/github/agent-memory-bench/results/tenants-6.0.4-clean2/tenants.json

## Store demo build (2026-11-07)
Checked on FalkorDB 6.0.4 (falkordb-py 1.8.1), scratch graphs deleted after:
- `datetime()` fails ("Unknown function 'datetime'"); `timestamp()` and `localdatetime()` work. Times are passed in from Python as epoch ms.
- `MATCH (n:Person|Customer)` fails (parse error at `|`). One `:Person` label with `me:true`.
- `MERGE (a)-[r:W {current:true}]->(s)` works.
- Read-only login: `~user_c* ~store_catalog -@all +graph.ro_query +info +ping`. Without `+info` the Python client cannot connect ("no permissions to run the 'info' command"). With it: reads user_c* and the catalog; write, GRAPH.LIST and other graphs are refused. Tested through the Python client (`scripts_load_store.py`).
- `docker compose` with `REDIS_ARGS=--aclfile` and a read-only mounted `users.acl` starts on a new empty volume; data and logins survive `docker compose down` and `up`.

## Naive baseline, real run (2026-11-07, `steps/0_naive.py`, gpt-5.4-mini, ledger $0.007)
Order tools only, no memory tools, three chats on a fresh Alice:
- chat 2: "Got it — I'll note that Maya is a medium now." Nothing was saved (no write tool exists).
- chat 3 ("Can I swap the jacket I bought my sister for her size?"): "it looks like the jacket you bought is **not marked as a gift** in the order history" and it lists the Denim Jacket in S. It does not know the jacket was for Maya or her size.
The opening beat holds: it fails for real.

## Live agent, real runs (2026-11-07, `steps/agent_live.py all`, gpt-5.4-mini)
Fixes found by real runs, each now in the code:
- The QA graph returned raw node objects; the answer step said "I don't know". Nodes and edges now become their properties.
- The model skipped the gift fact when it needed an item id first. `mark_gift` and `swap_options` now take the item's name in the customer's words.
- `my_orders` showed gift marks, so the model answered the open question from it with the item sizes ("Wool Scarf, size OS"). The memory agent's order list now has no gift marks; who and size-now go through `ask_memory`.
- The model's Cypher left out `{current:true}` and said Maya is "M and S". `ask_memory` has its own Cypher prompt: "For anything about now, match the edge with {current:true}".
- A model-written query failed with a type error and the agent gave up. `ask_memory` retries once with the error.
- **Real bad write (the refusal for Part 3):** in chat 2, "Maya is a medium now. And forget that I like outdoor stuff." the model called `save_family("Maya", "friend")` with a quote that was in the message, so the quote check passed and Maya became a friend. `check_write` now also requires the value (role, size or style) to be stated in the quote: `not saved: the quote 'Maya is a medium now' does not say 'friend'`.
