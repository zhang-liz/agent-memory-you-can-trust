"""Checks that both notebook tests run: the counts the text states, the Start here links, no graph left behind."""
import ast
import re

NUMBER = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
ANCHOR = re.compile(r'\s*<a id="[^"]*"></a>\s*$')
DEMO_GRAPHS = {"user_c1", "user_c2", "store_catalog"}  # what the notebook keeps when it ends


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")  # as scripts/toc.py makes the anchors


def number(word):
    return NUMBER.get(word.lower())


def check_text(nb, n_tools):
    """The counts the markdown states match the code; the lesson table and Start here match the headings."""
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

    # each part: "N lessons" in its text is the number of its lesson headings
    parts = [i for i, c in enumerate(cells) if c.cell_type == "markdown" and re.match(r"## \d\.", c.source)]
    lessons = {}
    for a, b in zip(parts, parts[1:] + [len(cells)]):
        heads = [ANCHOR.sub("", line)[4:] for c in cells[a:b] if c.cell_type == "markdown"
                 for line in c.source.splitlines()[:1] if line.startswith("### ")]
        lessons[ANCHOR.sub("", cells[a].source.splitlines()[0])] = heads
        if not re.match(r"## [5-8]\.", cells[a].source):
            continue
        for said in re.findall(r"\b(\w+)\s+lessons\b", "\n".join(c.source for c in cells[a:b] if c.cell_type == "markdown")):
            if number(said) is not None:
                assert number(said) == len(heads), (cells[a].source.splitlines()[0], said, heads)

    # the lesson table: one row per lesson of parts 5 to 8, in order; "Start here" and its links match
    setup = next(c.source for c in cells if c.cell_type == "markdown" and c.source.startswith("## 4."))
    rows = [[x.strip() for x in line.strip("|").split("|")] for line in setup.splitlines()
            if line.startswith("| ") and not line.startswith("| Section")]
    taught = [h for part, heads in lessons.items() if re.match(r"## [5-8]\.", part) for h in heads]
    assert [r[1] for r in rows] == taught, ([r[1] for r in rows], taught)
    start = [r[1] for r in rows if r[-1] == "yes"]
    said = re.search(r"start\s+with\s+the\s+(\w+)\s+lessons\s+marked", setup)
    assert said and number(said.group(1)) == len(start), (said, start)
    listed = re.findall(r"^\d+\. \[([^\]]+)\]\(#([^)]+)\)", setup, re.M)
    assert [name for name, _ in listed] == start, (listed, start)
    anchors = set(re.findall(r'<a id="([^"]+)"></a>', markdown))
    for name, link in listed:
        assert link == slug(name) and link in anchors, (name, link)

    # "the four code cells of this part" is the number of code cells in part 4
    a = parts[3]
    said = re.search(r"\bthe\s+(\w+)\s+code\s+cells\s+of\s+this\s+part", setup)
    assert said and number(said.group(1)) == sum(c.cell_type == "code" for c in cells[a:parts[4]]), said
    # "Five cases": the score lesson's cases
    cases = next(c.source for c in code if "CASES = [" in c.source and "CHAT_FACTS" in c.source)
    n_cases = len(next(n.value.elts for n in ast.parse(cases).body if isinstance(n, ast.Assign)
                       and getattr(n.targets[0], "id", "") == "CASES"))
    for said in re.findall(r"\b(\w+)\s+cases\b", markdown):
        if number(said) is not None:
            assert number(said) == n_cases, (said, n_cases)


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
