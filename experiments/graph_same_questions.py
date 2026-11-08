"""Offline test: the graph agent on the questions the Store baseline was asked.

    uv run python experiments/graph_same_questions.py [runs]
"""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "steps"))
from budget import spent  # noqa: E402
M_NOW = r"(?<!['’])\bM\b|(?i:medium)"  # size M or "medium"; not the m in "I'm" (case-sensitive M)

live = __import__("agent_live")
Q = {"history: S before": ("What size did Chloe wear before?", lambda r: bool(re.search(r"\b(S|small)\b", r))),
     "swap uses M": (live.SWAP, lambda r: bool(re.search(M_NOW, r))),
     "forgotten style unused": ("Which styles do I like?", lambda r: "outdoor" not in r.lower()),
     "open, clear wording: Chloe M, Noah L": (
         "Which gifts did I return, who were they for, and what size does each of those people wear now?",
         lambda r: bool(re.search(r"Chloe[^.\n]*\b(M|medium)\b", r, re.I) and re.search(r"Noah[^.\n]*\b(L|large)\b", r, re.I)))}
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1
tally = {k: 0 for k in Q}
for n in range(runs):
    print("=============== run", n + 1)
    a = live.chat1()
    live.say(a, "chat-2", live.CHAT2)
    for i, (k, (text, ok)) in enumerate(Q.items()):
        r = live.say(a, f"q-{i}", text)
        tally[k] += ok(r)
        print("PASS" if ok(r) else "FAIL", k)
for k, v in tally.items():
    print(f"  {v}/{runs}  {k}")
print(f"ledger: ${spent():.3f}")
live.reset_customer(1)
