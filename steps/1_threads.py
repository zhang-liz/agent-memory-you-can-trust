"""Step 7b, the restart beat: a new Python process reads the chat back from FalkorDBSaver.

    uv run python steps/agent_live.py all     # before the show: writes the chat-0 thread
    uv run python steps/1_threads.py          # any time later, in a new process: no model call
"""
from agent import build_agent

agent = build_agent(1)  # Alice; the saver lives in her graph, user_c1
state = agent.get_state({"configurable": {"thread_id": "chat-0"}})
messages = [m for m in state.values.get("messages", []) if m.type in ("human", "ai") and m.content]
for m in messages:
    print(f"{'Alice' if m.type == 'human' else 'agent'}: {m.content}")
assert messages and messages[0].content == "What was in my last order?", "chat-0 not found: run agent_live.py all first"
