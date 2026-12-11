"""Write the contents cell at the top of a notebook, with a link to each part, section and lesson, and the
links that move between parts.

Run it after any heading changes:  python3 scripts/toc.py webinar.ipynb
Each heading gets an anchor at its end, so the links work in JupyterLab, VS Code and the classic notebook.
Each part ("## " heading) gets a jump bar on the line under its heading: Contents and every part, the current
part in bold. The last markdown cell of each part ends with a "Back to contents" link. Each run removes the old
bar and link first and writes them again, so the result is the same however many times it runs.
"""
import json
import re
import sys

MARK = "## Contents"
ANCHOR = re.compile(r'\s*<a id="[^"]*"></a>\s*$')
BAR = re.compile(r"^\[Contents\]\(#contents\) · ")     # the jump bar under a part's heading
BACK = "[Back to contents](#contents)"
# the short name of each part in the jump bar; a part not listed here shows its whole heading
SHORT = {"Set up FalkorDB": "Set up", "Build the agent": "Build", "Use the memory": "Use",
         "What to remember": "Remember", "When to read and write": "Read and write",
         "How to store and find": "Store and find", "How to trust it": "Trust",
         "What to take to your own agent": "Your agent", "Use FalkorDB with other memory tools": "Other tools",
         # webinar-live.ipynb: each part is led by a question; the jump bar shows its plain name
         "Where does each customer's memory live?": "Set up FalkorDB",
         "How does the agent read and write memory?": "Build the agent",
         "Does it remember, across chats and when a fact changes?": "Talk to it",
         "How does it find the right fact?": "Find it", "How do we keep the prompt small?": "Keep the prompt small",
         "Can we trust what it remembers?": "Trust it", "What we built": "Recap"}


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def source(c):
    return "".join(c["source"])


def put(c, text):
    c["source"] = text.splitlines(keepends=True)


def short(text):
    m = re.match(r"(\d+)\. (.+)", text)
    return f"{m.group(1)} {SHORT.get(m.group(2), m.group(2))}" if m else SHORT.get(text, text)


def unlink(c):
    """The cell's text without the old jump bar and the old back link."""
    lines = source(c).split("\n")
    lines = [line for line in lines if not BAR.match(line)]
    while lines and lines[-1].strip() in ("", BACK):
        lines.pop()
    return "\n".join(lines)


def build(path):
    nb = json.load(open(path))
    cells = [c for c in nb["cells"] if not source(c).startswith(MARK)]  # the old contents cell
    heads, used = [], set()
    for c in cells[1:]:                                   # cell 0 is the title
        if c["cell_type"] != "markdown":
            continue
        lines = unlink(c).split("\n")
        for n, line in enumerate(lines):
            m = re.match(r"(#{2,4}) (.+)", line)
            if not m:
                continue
            level, text = len(m.group(1)), ANCHOR.sub("", m.group(2))
            s = slug(text)
            while s in used or s == "contents":
                s += "-2"
            used.add(s)
            lines[n] = f'{m.group(1)} {text} <a id="{s}"></a>'
            heads.append((level, text, s))
        put(c, "\n".join(lines))

    # the jump bar under each part's heading, and the back link at the end of each part
    parts = [(i, c) for i, c in enumerate(cells) if c["cell_type"] == "markdown" and source(c).startswith("## ")]
    names = [(ANCHOR.sub("", source(c).split("\n")[0][3:]), slug_of(source(c))) for _, c in parts]
    for k, (i, c) in enumerate(parts):
        links = ["[Contents](#contents)"] + [f"**{short(name)}**" if j == k else f"[{short(name)}](#{s})"
                                            for j, (name, s) in enumerate(names)]
        head, *rest = source(c).split("\n")
        while rest and not rest[0].strip():
            rest.pop(0)
        put(c, "\n".join([head, " · ".join(links), ""] + rest))
        end = parts[k + 1][0] if k + 1 < len(parts) else len(cells)
        last = next(c2 for c2 in reversed(cells[i:end]) if c2["cell_type"] == "markdown")
        put(last, source(last) + "\n\n" + BACK)

    out = [f'{MARK} <a id="contents"></a>', "",
           "Click a name to jump to it. Each part opens with a bar of links to the other parts, and ends with a link "
           "back here.",
           "In JupyterLab, the table of contents panel (View, Table of Contents) also lists every heading."]
    section = None
    for level, text, s in heads:
        link = f"[{text}](#{s})"
        if level == 2:
            out += ["", f"**{link}**"]
            section = None
        elif level == 3:
            out.append(f"- {link}")
            section = len(out) - 1
        elif section is not None:                         # lessons go on their section's line
            out[section] += (": " if out[section].count("](#") == 1 else " · ") + link
        else:
            out.append(f"- {link}")
    toc = {"cell_type": "markdown", "id": "contents", "metadata": {}, "source": "\n".join(out).splitlines(keepends=True)}
    nb["cells"] = cells[:1] + [toc] + cells[1:]
    open(path, "w").write(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    return len(heads)


def slug_of(text):
    """The anchor toc.py wrote on the first line of this cell."""
    return re.search(r'<a id="([^"]+)"></a>', text.split("\n")[0]).group(1)


if __name__ == "__main__":
    for p in sys.argv[1:] or ["webinar.ipynb"]:
        print(p, build(p), "links")
