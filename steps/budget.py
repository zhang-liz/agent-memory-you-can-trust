"""A hard dollar stop across every run. Each model reply adds its cost to a ledger file;
past the limit, the next model call raises. Prices are an assumed upper bound, not a quote."""
import json
import pathlib

from langchain_core.callbacks import BaseCallbackHandler

LIMIT_USD = 5.00
IN_PER_M, OUT_PER_M = 2.00, 10.00  # assumed ceiling per million tokens, set high on purpose
LEDGER = pathlib.Path(__file__).resolve().parent.parent / ".ledger.json"


def spent() -> float:
    return json.loads(LEDGER.read_text())["usd"] if LEDGER.exists() else 0.0


class Budget(BaseCallbackHandler):
    raise_error = True  # LangChain only logs callback errors unless this is set: without it the stop never stops

    def on_chat_model_start(self, *a, **k):
        if spent() >= LIMIT_USD:
            raise RuntimeError(f"hard stop: ${spent():.2f} spent, limit ${LIMIT_USD:.2f} ({LEDGER.name})")

    def on_llm_end(self, response, **k):
        cost = 0.0
        for gen in response.generations:
            for g in gen:
                u = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                cost += u.get("input_tokens", 0) / 1e6 * IN_PER_M + u.get("output_tokens", 0) / 1e6 * OUT_PER_M
        LEDGER.write_text(json.dumps({"usd": round(spent() + cost, 6)}))
