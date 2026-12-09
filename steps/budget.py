"""A hard dollar stop across every run. Each model reply adds its cost to a ledger file;
past the limit, the next model call raises. Prices are an assumed upper bound, not a quote."""
import json
import pathlib

LIMIT_USD = 5.00
IN_PER_M, OUT_PER_M = 2.00, 10.00  # assumed ceiling per million tokens, set high on purpose
LEDGER = pathlib.Path(__file__).resolve().parent.parent / ".ledger.json"


class SpendLimit(RuntimeError):
    """The ledger total is past the limit: no more model calls until it is raised."""


def spent() -> float:
    return json.loads(LEDGER.read_text())["usd"] if LEDGER.exists() else 0.0


def check():
    """Call before each model call. Raises once the limit is reached."""
    if spent() >= LIMIT_USD:
        raise SpendLimit(f"hard stop: ${spent():.2f} spent, limit ${LIMIT_USD:.2f} ({LEDGER.name})")


def charge(tokens_in: int, tokens_out: int):
    """Call after each model reply, with the token counts the model API returned."""
    cost = tokens_in / 1e6 * IN_PER_M + tokens_out / 1e6 * OUT_PER_M
    LEDGER.write_text(json.dumps({"usd": round(spent() + cost, 6)}))
