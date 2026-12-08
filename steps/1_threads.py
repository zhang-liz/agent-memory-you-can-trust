"""Step 7b, the restart beat: a new Python process reads the chat back from the customer's graph.

    uv run python steps/agent_live.py all     # before the show: writes the chat-0 chat
    uv run python steps/1_threads.py          # any time later, in a new process: no model call
"""
from agent import chat_history

messages = chat_history(1, "chat-0")  # Emma; her chat lives in her graph, user_c1
for who, text in messages:
    print(f"{'Emma' if who == 'Customer' else 'agent'}: {text}")
assert messages and messages[0][1] == "What was in my last order?", "chat-0 not found: run agent_live.py all first"
