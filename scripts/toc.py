"""Write the contents cell at the top of a notebook, with a link to each part, section and lesson.

Run it after any heading changes:  python3 scripts/toc.py webinar.ipynb
Each heading gets an anchor at its end, so the links work in JupyterLab, VS Code and the classic notebook.
"""
import json
import re
import sys

MARK = "## Contents"
ANCHOR = re.compile(r'\s*<a id="[^"]*"></a>\s*$')


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def build(path):
    nb = json.load(open(path))
    cells = [c for c in nb["cells"] if not "".join(c["source"]).startswith(MARK)]  # the old contents cell
    heads, used = [], set()
    for c in cells[1:]:                                   # cell 0 is the title
        if c["cell_type"] != "markdown":
            continue
        lines = "".join(c["source"]).split("\n")
        for n, line in enumerate(lines):
            m = re.match(r"(#{2,4}) (.+)", line)
            if not m:
                continue
            level, text = len(m.group(1)), ANCHOR.sub("", m.group(2))
            s = slug(text)
            while s in used:
                s += "-2"
            used.add(s)
            lines[n] = f'{m.group(1)} {text} <a id="{s}"></a>'
            heads.append((level, text, s))
        c["source"] = "\n".join(lines).splitlines(keepends=True)

    out = [MARK, "", "Click a name to jump to it."]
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


if __name__ == "__main__":
    for p in sys.argv[1:] or ["webinar.ipynb"]:
        print(p, build(p), "links")
