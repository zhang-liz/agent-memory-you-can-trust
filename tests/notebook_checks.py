"""Checks that both notebook tests run: the counts the text states, the lesson tables, the pictures and the links
between parts, no graph left behind."""
import ast
import re

NUMBER = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
ANCHOR = re.compile(r'\s*<a id="[^"]*"></a>\s*$')
DEMO_GRAPHS = {"user_c1", "user_c2", "store_catalog"}  # what the notebook keeps when it ends


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")  # as scripts/toc.py makes the anchors


def number(word):
    return NUMBER.get(word.lower())


def check_text(nb, n_tools, lesson_parts="[4-7]"):
    """The counts the markdown states match the code; each part's lesson table matches its headings.
    lesson_parts: the part numbers that hold lessons, as a regex class; None for a notebook with no lesson tables."""
    cells, code = nb.cells, [c for c in nb.cells if c.cell_type == "code"]
    markdown = "\n".join(c.source for c in cells if c.cell_type == "markdown")
    tools = next(c.source for c in code if "READ_TOOLS = [" in c.source)
    lists = {n.targets[0].id: len(n.value.elts) for n in ast.parse(tools).body
             if isinstance(n, ast.Assign) and isinstance(n.value, ast.List)}
    assert lists["WRITE_TOOLS"] + lists["READ_TOOLS"] == n_tools, (lists, n_tools)
    stated = [("".join(said), n_tools) for said in re.findall(r"\bAll\s+(\w+)\s+tools\b|\bagent's\s+(\w+)\s+tools\b", markdown)]
    stated += [(said, n_tools + 2) for said in re.findall(r"\bthe\s+(\w+)\s+tools\s+(?:to\s+the\s+model|for\s+one\s+turn)", markdown)]
    stated += [(said, lists["READ_TOOLS"]) for said in re.findall(r"\bThe\s+(\w+)\s+read\s+tools\b", markdown)]
    stated = [(said, n) for said, n in stated if said.lower() in NUMBER]   # "the agent's read tools" states no count
    assert len(stated) >= 4, stated
    for said, n in stated:
        assert number(said) == n, (said, n)

    # each part: "N lessons" in its text is the number of its lesson headings (parts 4 to 7 are the lessons)
    parts = [i for i, c in enumerate(cells) if c.cell_type == "markdown" and re.match(r"## \d\.", c.source)]
    for a, b in zip(parts, parts[1:] + [len(cells)]):
        if lesson_parts is None or not re.match(rf"## {lesson_parts}\.", cells[a].source):
            continue
        heads = [ANCHOR.sub("", line)[4:] for c in cells[a:b] if c.cell_type == "markdown"
                 for line in c.source.splitlines()[:1] if line.startswith("### ")]
        name = ANCHOR.sub("", cells[a].source.splitlines()[0])
        for said in re.findall(r"\b(\w+)\s+lessons\b", "\n".join(c.source for c in cells[a:b] if c.cell_type == "markdown")):
            if number(said) is not None:
                assert number(said) == len(heads), (name, said, heads)
        # the part's lesson table, in its first cell: one row per lesson heading, in order
        rows = [[x.strip() for x in line.strip("|").split("|")] for line in cells[a].source.splitlines()
                if line.startswith("| ") and not line.startswith("| Lesson |")]
        assert [r[0] for r in rows] == heads, (name, [r[0] for r in rows], heads)

    # "Five cases": the score lesson's cases
    cases = next(c.source for c in code if "CASES = [" in c.source and "CHAT_FACTS" in c.source)
    n_cases = len(next(n.value.elts for n in ast.parse(cases).body if isinstance(n, ast.Assign)
                       and getattr(n.targets[0], "id", "") == "CASES"))
    for said in re.findall(r"\b(\w+)\s+cases\b", markdown):
        if number(said) is not None:
            assert number(said) == n_cases, (said, n_cases)


# Liz, 2026-12-09: "No matter where they are in the notebook, they can easily jump to another section without
# endlessly scrolling" and "I don't want you to start thinking inside lessons versus live. Everything will be live."
SPLIT_WORDS = r"lesson setup|take-home|take home|\bstart here\b|you can skip|\boptional\b(?![ -]match)"


def check_navigation(nb, root, pictures="part"):
    """The big picture at the top; each part ("## " heading): the jump bar under its heading, its picture (on disk,
    docs/diagrams/<pictures>_N.png)
    and a "where you are" line, and at its end a recap and the link back to the contents. No words that split
    the notebook into live and extra."""
    cells = nb.cells
    markdown = "\n".join(c.source for c in cells if c.cell_type == "markdown")
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', markdown))
    assert cells[1].source.startswith('## Contents <a id="contents"></a>'), "run python3 scripts/toc.py"
    assert "View, Table of Contents" in cells[1].source
    first = next(i for i, c in enumerate(cells) if c.source.startswith("## 1."))
    big = re.findall(r'<img src="(docs/diagrams/big_picture\.png)"', "\n".join(c.source for c in cells[:first]))
    assert big and (root / big[0]).exists(), "the big picture, above part 1"
    heads = [i for i, c in enumerate(cells) if c.cell_type == "markdown" and c.source.startswith("## ")
             and not c.source.startswith("## Contents")]
    numbered = [i for i in heads if re.match(r"## \d+\. ", cells[i].source)]
    assert [int(re.match(r"## (\d+)\.", cells[i].source).group(1)) for i in numbered] == list(range(1, len(numbered) + 1))
    for a, b in zip(heads, heads[1:] + [len(cells)]):
        head, bar = cells[a].source.splitlines()[:2]
        links = re.findall(r"\]\(#([^)]+)\)", bar)
        assert bar.startswith("[Contents](#contents) · ") and len(links) == len(heads), (head, bar)
        assert set(links) <= anchors and re.search(r"· \*\*[^*]+\*\*", bar), (head, bar)
        last = cells[b - 1]
        assert last.cell_type == "markdown" and last.source.rstrip().endswith("[Back to contents](#contents)"), head
        if a not in numbered:
            continue
        n = int(re.match(r"## (\d+)\.", head).group(1))
        pic = re.search(rf'<img src="(docs/diagrams/{pictures}_(\d+)\.png)"', cells[a].source)
        assert pic and int(pic.group(2)) == n and (root / pic.group(1)).exists(), f"part {n}: its picture"
        assert "**Where you are:**" in cells[a].source, f"part {n}: the where you are line"
        assert last.source.startswith("**What you built"), f"part {n}: the recap at its end"
        if not last.source.startswith("**What you built in parts"):           # the big recap after part 3 is longer
            bullets = re.findall(r"^- ", last.source.split("**Try this:**")[0], re.M)
            assert 1 <= len(bullets) <= 3, f"part {n}: a recap of 3 bullets at most"
    assert any(c.source.startswith("**What you built in parts") for c in cells), "the larger recap"
    split = re.findall(SPLIT_WORDS, markdown, re.I)
    assert not split, f"words that split the notebook into live and extra: {split}"


def check_graphs(nb, before, after):
    """The notebook leaves only its own graphs, and its first cleanup cell names every graph it makes."""
    code = [c for c in nb.cells if c.cell_type == "code"]
    cleanup = next(c.source for c in code if "# the demo's graphs" in c.source)
    listed = set(re.findall(r'"(\w+)"', cleanup)) - {"ACL", "DELUSER", "agent_c1"}
    made = set(re.findall(r'"((?:user|store|trial)_c\w*)"', "\n".join(c.source for c in code))) - {"user_c"}
    assert made <= listed, f"add to the cleanup cell: {sorted(made - listed)}"
    assert not (set(after) & (listed - DEMO_GRAPHS)), f"left behind: {sorted(set(after) & (listed - DEMO_GRAPHS))}"
    assert set(after) - set(before) <= DEMO_GRAPHS, f"left behind: {sorted(set(after) - set(before) - DEMO_GRAPHS)}"
    assert DEMO_GRAPHS <= set(after), sorted(after)


# ---------------------------------------------------------------- the agent's steps are in the cells
# Liz, 2026-12-09: "show as much as possible to the user how to actually do it" and "No helper calls that hide the
# steps." The agent the notebook builds calls only code defined in its cells. steps/memory.py and steps/agent.py
# keep the same code for stage.py, the scripts and the tests; these names must be the same text in both places.
STEPS = {
    "memory": """STAGE stage QUERY_LOG ASK_LOG PROMOTE_LOG ALARM_LOG clear_logs reads as_text norm said_in WORDS NAME
                 check_write known staged_family SMALL_WORDS ITEM_SEARCH search_words find_items check_and_stage RETURN_DAYS SCHEMA CYPHER_PROMPT write_query
                 FACT_EDGES MEMORY_LABELS MEMORY_EDGES PRIVATE REL BARE INNER NODE CLAUSE_END strip_strings
                 edges_have_a_type passed_on memory_labels_only aliases returns_both filters_current edges_in_schema
                 QUERY_RULES missing_current plain run_model_query do_ask_memory log ALLOWED recheck recheck_gift slot same
                 PERSON WRITE_SIZE WRITE_FAMILY WRITE_LIKE WRITE_FORGET WRITE_GIFT WRITE STATUSES PromoteAlarm mark write
                 staged_candidates verdicts promote chat_texts write_after_turn memory_note SAVE_MESSAGE READ_CHAT
                 save_message read_chat PROFILE profile_text""".split(),
    "agent": """PROMPT Turn stage_checked save_size save_family like_style forget_style mark_gift read_rows MY_ORDERS
                my_orders GIFT_SIZE STOCK_IN_SIZE swap_options ask_memory WRITE_TOOLS READ_TOOLS arguments spec call_tool
                run_turn Agent""".split(),
    "llm": ["MoneyStop"],
}
# a name a cell defines that steps/ also defines, on purpose not the same text, and why
NOT_THE_SAME = {
    "model_client": "the notebook's client: the model API with the dollar stop, or the no-key replay (llm.py also "
                    "serves a local model)",
    "chat": "the notebook's chat prints each step of the turn; agent.py's returns the reply, for the scripts",
}


def definitions(source):
    """{name: [text, ...]} for each top-level def, class and assignment in the source."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names, start = [node.name], min([node.lineno] + [d.lineno for d in node.decorator_list])
        elif isinstance(node, ast.Assign):
            names, start = [t.id for t in node.targets if isinstance(t, ast.Name)], node.lineno
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names, start = [node.target.id], node.lineno
        else:
            continue
        text = "\n".join(source.splitlines()[start - 1:node.end_lineno])
        for name in names:
            found.setdefault(name, []).append(text)
    return found


def check_same_text(nb, steps_dir, steps=STEPS, not_the_same=NOT_THE_SAME):
    """Each step of the agent is defined in exactly one code cell, as the same text as in steps/; any other name a
    cell shares with those modules is the same text too, or is listed in not_the_same with a reason."""
    cells = {}
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code":
            for name, texts in definitions(c.source).items():
                cells.setdefault(name, []).extend((i, t) for t in texts)
    repo = {}
    for module, names in steps.items():
        for name, texts in definitions((steps_dir / f"{module}.py").read_text()).items():
            repo.setdefault(name, set()).add(texts[-1])
        for name in names:
            assert len(cells.get(name, [])) == 1, f"one code cell defines {name} ({module}.py): {cells.get(name)}"
    for name, found in cells.items():
        if name in repo and name not in not_the_same:
            for i, text in found:
                assert text in repo[name], f"cell {i}: {name} is not the same text as in steps/"


# The repo code a cell may call: plumbing that is not a step of the agent, each with why it stays in steps/.
REPO_MODULES = ("store", "store_data", "memory", "llm", "budget", "show", "replay", "agent", "agent_local",
                "agent_live", "stage", "0_naive", "5_multi_agent", "6_evals", "7_behavior_evals")
APPROVED = {
    "store.customer_params": "the demo data: the load parameters of one customer",
    "store.store_json": "the demo data: the store's file",
    "store_data.customer": "the demo data: Emma and Bob",
    "store.now_ms": "a time helper: the time now, in epoch milliseconds",
    "store.DAY_MS": "a time helper: one day, in milliseconds",
    "show.draw": "display code: the picture of a customer's memory",
    "llm.NAME": "a model setting: the model's name, from .env",
    "llm.no_model": "a model setting: whether a model can be called",
    "llm.local": "a model setting: whether the model server runs on this machine (free: no dollar stop)",
    "replay.scripted_model": "the no-key replay: with no model key, recorded replies play",
    "budget.check": "the ledger of the dollar stop: stop before a call past the limit",
    "budget.charge": "the ledger of the dollar stop: add the cost of a call",
    "budget.spent": "the ledger of the dollar stop: the total so far",
    "budget.SpendLimit": "the ledger of the dollar stop: the error it raises",
    "budget.LIMIT_USD": "the ledger of the dollar stop: the limit",
    "budget.IN_PER_M": "the ledger of the dollar stop: the price of input tokens",
    "budget.OUT_PER_M": "the ledger of the dollar stop: the price of output tokens",
}


def repo_calls(nb):
    """[(cell index, 'module.name'), ...]: each name a code cell uses from a repo module."""
    modules, used = {}, []
    trees = [(i, ast.parse(c.source)) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    for i, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in REPO_MODULES:
                        modules[a.asname or a.name] = a.name
            elif isinstance(node, ast.ImportFrom) and node.module in REPO_MODULES:
                used += [(i, f"{node.module}.{a.name}") for a in node.names]
            elif isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("__import__", "import_module"):
                used.append((i, f"{ast.unparse(node)}"))
    for i, tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
                used.append((i, f"{modules[node.value.id]}.{node.attr}"))
    return used


def check_repo_calls(nb, approved=APPROVED):
    """No code cell calls repo code that is not on the approved list."""
    bad = [(i, call) for i, call in repo_calls(nb) if call not in approved]
    assert not bad, "a cell uses repo code that is not approved (cell index, call): " + repr(bad)
