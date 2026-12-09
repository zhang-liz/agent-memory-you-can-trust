"""The model client. One setting picks the model (MODEL in .env); any OpenAI-compatible endpoint with
tool calling works.

client() returns an object with the model SDK's own call, client.chat.completions.create(...), and
a hard dollar stop on each call (steps/budget.py). With no key (or NB_NO_MODEL=1) it returns a
scripted stand-in with the same call (steps/replay.py), so the notebook and the tests need no key.

A local model (OPENAI_BASE_URL on this machine, as in webinar-local.ipynb) is free: its calls skip the dollar
stop, and get a longer timeout. If the local server is not up, or has not pulled MODEL, the scripted model runs."""
import functools
import json
import os
import urllib.request
from types import SimpleNamespace
from urllib.parse import urlparse

from dotenv import load_dotenv

import budget

load_dotenv()
PROVIDERS = ("openai:",)  # MODEL=openai:gpt-5.4-mini names the model gpt-5.4-mini
_MODEL = os.getenv("MODEL", "no-model")
NAME = _MODEL.split(":", 1)[1] if _MODEL.startswith(PROVIDERS) else _MODEL  # a local tag such as "qwen3.5:9b" stays whole


def local():
    """True when the model server runs on this machine (OPENAI_BASE_URL is localhost): no money is spent."""
    return urlparse(os.getenv("OPENAI_BASE_URL", "")).hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0")


@functools.cache
def _local_has_model():
    """The local server answers and has pulled the model."""
    try:
        with urllib.request.urlopen(os.environ["OPENAI_BASE_URL"].rstrip("/") + "/models", timeout=2) as r:
            return NAME in {m["id"] for m in json.load(r)["data"]}
    except Exception:  # noqa: BLE001 - no server: the scripted model runs
        return False


def no_model():
    """True when no model can be called: no key, no MODEL setting, NB_NO_MODEL=1 (the tests),
    or a local server that is not up or has not pulled the model."""
    return (os.getenv("NB_NO_MODEL") == "1" or not os.getenv("OPENAI_API_KEY") or not os.getenv("MODEL")
            or (local() and not _local_has_model()))


class _Completions:
    def __init__(self, real, free=False):
        self._real, self._free = real, free

    def create(self, **kw):
        if self._free:                      # a local model: no money is spent, so no stop and no charge
            return self._real.create(**kw)
        budget.check()                      # the stop: no call once the limit is reached
        out = self._real.create(**kw)
        budget.charge(out.usage.prompt_tokens, out.usage.completion_tokens)
        return out


class Client:
    """The SDK client, with the dollar stop around its one call (none for a local model)."""

    def __init__(self):
        from openai import OpenAI
        timeout = 600 if local() else 90    # a local turn can take 100 s or more
        self.chat = SimpleNamespace(completions=_Completions(OpenAI(timeout=timeout, max_retries=2).chat.completions,
                                                             free=local()))


def client():
    if no_model():
        from replay import scripted_model
        return scripted_model()
    return Client()
