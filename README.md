# Sales agent memory on FalkorDB

One notebook that builds an agent memory for a sales team, step by step:
[`Sales agent memory on FalkorDB.ipynb`](Sales%20agent%20memory%20on%20FalkorDB.ipynb).

| Step | What it adds |
|---|---|
| 0 | Setup: FalkorDB locally, and a model you can switch (local Qwen, OpenAI or Claude) |
| 1 | The skeleton: people, companies, deals, activities, and dated facts |
| 2 | The account summary, search, and the agent answering a question |
| 3 | Three questions only a graph answers well |
| 4 | The learning loop: remember which plays win |
| 5 | Company brain: support and product join the same graph |
| 6 | Trust: time travel, proof, contradictions, forgetting and access |
| 7 | Matching the right person |
| 8 | Context graph: why the agent decided, and what a bad source affected |
| 9 | Testing the memory |

Each step adds a few nodes and links, then redraws the schema so you can watch the graph grow.
[`helpers.py`](helpers.py) holds the plumbing: the model clients, the stored answers used when
no model is connected, and the drawings.
All companies and people in it are made up.

## Run it

1. Start FalkorDB. The browser view is at http://localhost:3000.

   ```bash
   docker run -p 6379:6379 -p 3000:3000 -it --rm falkordb/falkordb:latest
   ```

2. Set your OpenAI key, then start Jupyter and open the notebook.

   ```bash
   export OPENAI_API_KEY="your key"
   pip install jupyterlab
   jupyter lab "Sales agent memory on FalkorDB.ipynb"
   ```

3. Run the cells from the top. A cell in Step 0 installs the Python packages.

To pick another model, edit the Settings cell: `PROVIDER = "anthropic"` for Claude, or
`PROVIDER = "ollama"` and `EMBED_PROVIDER = "ollama"` for Qwen on your own computer:

```bash
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

With no key and no FalkorDB server, the notebook still runs: it uses FalkorDBLite (FalkorDB
inside Python) and stored sample answers.

## License

MIT ([LICENSE](LICENSE)).
