"""The model's stand-in when no model can be called (no key, or NB_NO_MODEL=1 in the tests).

For Emma's chat 1 and chat 2 a scripted model makes the same tool calls a real run makes. The agent,
its hooks, the tools, the checks before a save, the stored chat and the write after the turn are the
real ones, so every later step has real state to read. For chat 3 (the swap) it calls the real
swap_options tool, so the reads are real. Any other chat is skipped with one plain line.

    uv run python steps/replay.py chat-1     # put Emma's graph where it is after chat 1
    uv run python steps/replay.py chat-2     # ... after chat 2 (the stage backup if a model cell fails)
"""
import sys

import memory as M
from store import ADMIN, HOST, PORT, graph_name, reset_customer

EMMA = 1


def script():
    """What the agent saves from chat 1 and chat 2. The quotes are Emma's words."""
    from agent_live import CHAT1, CHAT2, SWAP
    return {
        "chat-1": (CHAT1, [("save_size", {"person": "me", "size": "M", "quote": "I wear a medium"}),
                           ("like_style", {"style": "outdoor", "quote": "I like outdoor stuff"}),
                           ("save_family", {"name": "Chloe", "role": "sister", "quote": "My sister Chloe"}),
                           ("save_size", {"person": "Chloe", "size": "S", "quote": "Chloe wears a small"}),
                           ("mark_gift", {"item": "denim jacket", "person": "Chloe",
                                          "quote": "The denim jacket in my last order was a gift for Chloe"})]),
        "chat-2": (CHAT2, [("save_size", {"person": "Chloe", "size": "M", "quote": "Chloe is a medium now"}),
                           ("forget_style", {"style": "outdoor", "quote": "forget that I like outdoor stuff"})]),
        "chat-3": (SWAP, [("swap_options", {"item": "denim jacket"})]),
    }


SKIPPED = "(skipped: this cell needs a model key)"


def scripted_model():
    """A stand-in for the model. For Emma's scripted messages it makes the tool calls of script(), one per
    step, then one closing line. For any other message it says the cell needs a model key."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    by_text = {text: (thread, calls) for thread, (text, calls) in script().items()}

    class Scripted(BaseChatModel):
        @property
        def _llm_type(self):
            return "scripted"

        def bind_tools(self, tools, **kw):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            last = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
            done = sum(isinstance(m, ToolMessage) for m in messages[last + 1:])
            thread, calls = by_text.get(M._text(messages[last].content), (None, None))
            if calls is None:
                reply = AIMessage(SKIPPED)
            elif done < len(calls):
                name, args = calls[done]
                reply = AIMessage("", tool_calls=[{"name": name, "id": f"call-{done}", "args": args}])
            elif thread == "chat-3":
                reply = AIMessage("(no model key: a scripted model called the swap tool for this chat; its reads are real)")
            else:
                reply = AIMessage("(no model key: a scripted model made the saves for this chat, through the same "
                                  "tools and the same write path)")
            return ChatResult(generations=[ChatGeneration(message=reply)])

    return Scripted()


def replay(thread):
    """One chat turn for Emma with the scripted model in place of the real one."""
    import agent as A
    A.chat(A.build_agent(EMMA, model=scripted_model()), thread, script()[thread][0])  # never the real model


def recover(to="chat-2"):
    """Put Emma's graph where it is after chat 1 ("chat-1") or after chat 2 ("chat-2"). No model."""
    assert to in ("chat-1", "chat-2"), f"chat-1 or chat-2, not {to!r}"
    reset_customer(EMMA)
    M.save(M.write_graph(EMMA), kind="like", person="me", value="casual",  # the notebook's "Save a fact" cell
           quote="I like casual stuff", thread="setup")
    replay("chat-1")
    if to == "chat-2":
        replay("chat-2")
    for log in (M.QUERY_LOG, M.ASK_LOG, M.PROMOTE_LOG, M.ALARM_LOG):
        log.clear()
    print(f"Emma's graph is as it is after {to}.")


if __name__ == "__main__":
    recover(sys.argv[1] if len(sys.argv) > 1 else "chat-2")
