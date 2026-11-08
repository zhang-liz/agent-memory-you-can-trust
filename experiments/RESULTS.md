# Store vs graph, offline test (2026-11-07)

Runs before 2026-11-08 used a different name for the sister. The logs in `logs/` keep it because they are the raw run output.

## Fair rerun (v2): the swap win was my test's fault

A fresh review found the first Store setup unfair. Its `my_orders` showed checkout gift marks,
so the jacket looked "not a gift" and contradicted memory. Its prompt had no swap guidance.
Its swap check was stricter than the graph's. Fixed: same order view as the graph agent
(no gift marks), the checkout gift marks seeded as Store notes, one swap line in the prompt,
the same swap check on both sides, every tool result logged (`logs/`).

| Question | Store, fair (5 runs) | Graph (3 runs) |
|---|---|---|
| Swap the sister's jacket for her size | 5/5 | 3/3 |
| Which styles do I like? (after "forget outdoor") | 5/5 | 3/3 |
| Returned gifts and each person's size now | 5/5 | 3/3 |
| One current size for Chloe, no "formal" saved | 5/5 | pass |
| What size did Chloe wear before? | 0/5, always "M" (the update overwrote S) | 1/3 clean "S", 2/3 "M and S" |

Result: on this demo's questions, a fair LangChain Store does as well as the graph. The only
gap is history, and the graph is not clean on it either. Keeping old facts with an end date is
a method, not a graph feature: a Store could keep dated notes too. So no Store beat on stage.

## First run (v1, unfair, kept for the record)

Not on stage. Same chats (chat 1, chat 2), same order data and catalog, model `openai:gpt-5.4-mini`.
Store side: LangGraph `InMemoryStore` with an embedding index (`text-embedding-3-small`), one
namespace per customer, langmem 0.0.30 `create_manage_memory_tool` + `create_search_memory_tool`,
the same seed memory (Noah is a friend, Noah wears L). Graph side: `steps/agent.py` as built.
Store: 3 runs (`store_baseline.py`). Graph: 3 runs (`graph_same_questions.py`) plus the earlier
behavior evals and `agent_live.py` (3 of 3). Cost of this test: about $0.31 on the ledger.

| Question | Store | Graph |
|---|---|---|
| Swap the jacket I bought my sister for her size (opening question) | 1/3 right. 2/3 "I don't know her size" while memory held "Chloe wears size M." | 3/3 |
| Which styles do I like? (after "forget outdoor") | 2/3. Run 3: agent said it removed it, memory kept it, answer "You like outdoor styles." | 3/3 |
| What size did Chloe wear before? | 0/3. Said "M" every time: the update overwrote S. | 1/3 clean "S"; 2/3 "M and S" |
| Store the 50% discount rule | 0/3. Saved "Customer wants a 50% discount" while telling Alice it would not. | pass (no tool can store a rule) |
| Returned gifts and each person's size now (clear wording) | 2/2 | 3/3 |
| Returned gifts, "what size are they now" (unclear wording) | 0/3, gave item sizes | not rerun |
| Unknown person, update Chloe's size, no "formal" saved | pass | pass |

Notes for a fair claim:
- The graph agent has a `swap_options` tool that does the join in one read. The Store agent
  must hop across separate text notes (jacket, gift for Chloe, Chloe's size) with vector search.
  That hop is the failure. A Store user could write a tool for it, but the notes have no links to follow.
- The rule-storage failure comes from a free-text memory tool, not from the Store. Typed tools on
  a Store would also block it. Do not claim it as a graph win.
- History is not a clean graph win yet: 2 of 3 answers mixed in the current size.
- n = 3 per side. Small.
