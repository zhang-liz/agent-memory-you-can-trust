# Contributing

Thanks for helping. This repo is the code from a webinar, so it stays small on purpose:
one store assistant, one way to do each step. Fixes and clearer code are welcome. New
features are welcome as an issue first, so we can talk about where they fit.

## Set up

Follow "Start" in the README. `uv run verify.py` must print no FAIL line (SKIP for the model key is fine).

## Before you open a pull request

These checks need no model and no API key:

```bash
docker compose up -d
uv run verify.py
uv run python tests/test_tools.py   # prints OK: ... at the end
```

GitHub runs the same checks on every pull request (`.github/workflows/checks.yml`).

`tests/test_stage.py` and the `stage.py` beats call the model and cost money.
Run them only if your change touches the agent's replies, and say so in the pull request.

## Rules for changes

- Pin exact versions of runtime dependencies in `pyproject.toml` and commit `uv.lock`.
- Keep the memory rules: typed write tools, stage then one checked write,
  end dates instead of overwrites, one graph per customer, exact tests on the graph.
- Never commit `.env` or a real password. `users.acl` holds local demo passwords only.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
