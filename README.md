# How to Build Memory for Long-Running Agents You Can Trust

One notebook that builds the memory for a CRM agent, step by step:
[`memory-for-long-running-agents.ipynb`](memory-for-long-running-agents.ipynb).

![The whole memory after the notebook, in the FalkorDB browser: 71 nodes and 102 links](images/falkordb-browser-full-graph.gif)

*The whole memory after the notebook, in the FalkorDB browser: 71 nodes, 102 links, 12 kinds of nodes and 16 kinds of links.*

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

The notebook is saved with the results of a real run with OpenAI, so you can read every
answer on GitHub before you run it yourself.

## Run it

You need [Docker](https://www.docker.com/products/docker-desktop/) and Python.

1. Get the code.

   ```bash
   git clone https://github.com/zhang-liz/agent-memory-you-can-trust.git
   cd agent-memory-you-can-trust
   ```

2. Start FalkorDB. The browser view is at http://localhost:3000.

   ```bash
   docker run -p 6379:6379 -p 3000:3000 -it --rm falkordb/falkordb:latest
   ```

3. Start Jupyter and open the notebook.

   ```bash
   pip install jupyterlab
   jupyter lab memory-for-long-running-agents.ipynb
   ```

4. Run the cells from the top. A cell in Step 0 installs the Python packages. Then pick your
   model: type `openai`, `anthropic` (Claude) or `ollama` (Qwen on your own computer) in one
   line, and paste your API key in the box that appears. The key is hidden and never saved in the
   notebook. Then a check cell makes sure FalkorDB and your model are ready, and tells you how to
   fix anything that is missing.

For Qwen, get the models with [Ollama](https://ollama.com) first:

```bash
ollama pull qwen3.5:9b
ollama pull nomic-embed-text
```

With no key, the notebook still runs on stored sample answers. FalkorDB must be running (step 2).

## License

MIT ([LICENSE](LICENSE)).
