"""The model client. One setting picks the model (MODEL in .env); any model with tool calling works.

client() returns an object with the model SDK's own call, client.chat.completions.create(...), and
a hard dollar stop on each call (steps/budget.py). With no key (or NB_NO_MODEL=1) it returns a
scripted stand-in with the same call (steps/replay.py), so the notebook and the tests need no key."""
import os
from types import SimpleNamespace

from dotenv import load_dotenv

import budget

load_dotenv()
NAME = os.getenv("MODEL", "no-model").split(":")[-1]  # "provider:name" or "name"


def no_model():
    """True when no model can be called: no key, no MODEL setting, or NB_NO_MODEL=1 (the tests)."""
    return os.getenv("NB_NO_MODEL") == "1" or not os.getenv("OPENAI_API_KEY") or not os.getenv("MODEL")


class _Completions:
    def __init__(self, real):
        self._real = real

    def create(self, **kw):
        budget.check()                      # the stop: no call once the limit is reached
        out = self._real.create(**kw)
        budget.charge(out.usage.prompt_tokens, out.usage.completion_tokens)
        return out


class Client:
    """The SDK client, with the dollar stop around its one call."""

    def __init__(self):
        from openai import OpenAI
        self.chat = SimpleNamespace(completions=_Completions(OpenAI(timeout=90, max_retries=2).chat.completions))


def client():
    if no_model():
        from replay import scripted_model
        return scripted_model()
    return Client()
