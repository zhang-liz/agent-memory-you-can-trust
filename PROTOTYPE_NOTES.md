# Build notes

Facts checked while building the store demo. Versions: FalkorDB 6.0.4, langchain 1.4.9,
langgraph 1.2.20, langchain-falkordb 0.2.0, falkordb-py 1.8.1, Python 3.12.
Since 2026-12-07 the demo runs FalkorDB 6.2.1 (image `6.2.1-redis`) and falkordb-py 1.8.2; the notes below
were checked on 6.0.4. Checked again on 6.2.1: still no `datetime()`; `MATCH (p:Person {name: c.person})`
now matches.

A real bug from the first prototype, kept for Part 3: saving the same fact twice with `CREATE`
in place of `MERGE` made a duplicate edge (`steps/6_evals.py` brings it back on purpose).

## Store demo build (2026-11-07)
Checked on FalkorDB 6.0.4 (falkordb-py 1.8.1), scratch graphs deleted after:
- `datetime()` fails ("Unknown function 'datetime'"); `timestamp()` and `localdatetime()` work. Times are passed in from Python as epoch ms.
- `MATCH (n:Person|Customer)` fails (parse error at `|`). One `:Person` label with `me:true`.
- `MERGE (a)-[r:W {current:true}]->(s)` works.
- Read-only login: `~user_c* ~store_catalog -@all +graph.ro_query +info +ping`. Without `+info` the Python client cannot connect ("no permissions to run the 'info' command"). With it: reads user_c* and the catalog; write, GRAPH.LIST and other graphs are refused. Tested through the Python client (`scripts_load_store.py`).
- `docker compose` with `REDIS_ARGS=--aclfile` and a read-only mounted `users.acl` starts on a new empty volume; data and logins survive `docker compose down` and `up`.

## Scale load on a laptop (2026-11-07, Q&A only, not on stage)

FalkorDB 6.0.4 in Docker with 7.7 GB, 8 loader threads. `used_memory` from INFO.

| Customer graphs | Load time | Memory | `--check` |
|---|---|---|---|
| 10,000 | 6.7 s | 1.71 GB | pass: one deleted, Emma's swap answer unchanged |
| 30,000 | 13.3 s (20,000 new) | 5.27 GB | pass |

About 176 KB per customer graph, in a straight line. 100,000 would need about 18 GB, more than
the laptop's Docker. The 100,000+ graphs figure comes from a FalkorDB client in production, not
from a load test here. Trimmed back to 2,000 graphs after the test.

## Naive baseline, real run (2026-11-07, `steps/0_naive.py`, gpt-5.4-mini, ledger $0.007)
Order tools only, no memory tools, three chats on a fresh Emma:
- chat 2: "Got it — I'll note that Chloe is a medium now." Nothing was saved (no write tool exists).
- chat 3 ("Can I swap the jacket I bought my sister for her size?"): "it looks like the jacket you bought is **not marked as a gift** in the order history" and it lists the Denim Jacket in S. It does not know the jacket was for Chloe or her size.
The opening beat holds: it fails for real.

## Live agent, real runs (2026-11-07, `steps/agent_live.py all`, gpt-5.4-mini)
Fixes found by real runs, each now in the code:
- The QA graph returned raw node objects; the answer step said "I don't know". Nodes and edges now become their properties.
- The model skipped the gift fact when it needed an item id first. `mark_gift` and `swap_options` now take the item's name in the customer's words.
- `my_orders` showed gift marks, so the model answered the open question from it with the item sizes ("Wool Scarf, size OS"). The memory agent's order list now has no gift marks; who and size-now go through `ask_memory`.
- The model's Cypher left out `{current:true}` and said Chloe is "M and S". `ask_memory` has its own Cypher prompt: "For anything about now, match the edge with {current:true}".
- A model-written query failed with a type error and the agent gave up. `ask_memory` retries once with the error.
- **Real bad write (the refusal for Part 3):** in chat 2, "Chloe is a medium now. And forget that I like outdoor stuff." the model called `save_family("Chloe", "friend")` with a quote that was in the message, so the quote check passed and Chloe became a friend. `check_write` now also requires the value (role, size or style) to be stated in the quote: `not saved: the quote 'Chloe is a medium now' does not say 'friend'`.
