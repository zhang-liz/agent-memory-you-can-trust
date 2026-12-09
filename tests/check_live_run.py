"""Check a saved live run of webinar.ipynb (a notebook run with a model, its outputs saved). Free: no model, no DB.

    python3 tests/check_live_run.py out-openai.ipynb

It fails (exit 1) and lists each cell, by index and heading, where:
  (a) the two sides of a before/after print the same text, or nearly: WITHOUT X and WITH X, MEMORY OFF and MEMORY ON,
      THE WHOLE CHAT and THE SUMMARY + LAST n (each side: the rest of its label line and the indented text under it).
      Same after lowercasing and dropping punctuation, or more than 85% alike (difflib ratio), counts as the same.
  (b) an output holds an em or en dash
  (c) an output holds a letter that is not a Latin letter (a stray word in another script)
  (d) a cell has an error output
Otherwise it prints OK.
"""
import difflib
import json
import re
import sys
import unicodedata

# a side label starts a line; its text is the rest of that line and the indented lines under it
BEFORE = re.compile(r"^(?:WITHOUT (?P<what>THE [A-Z' ]+)|MEMORY OFF|THE WHOLE CHAT)(?P<rest>.*)$")
SIMILAR = 0.85    # two sides more alike than this teach nothing


def plain(text):
    """Lowercase, no punctuation, single spaces."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


AFTER = re.compile(r"^(?:WITH (?P<what>THE [A-Z' ]+)|MEMORY ON|THE SUMMARY \+ LAST \d+)(?P<rest>.*)$")


def output_text(cell):
    """The printed text of a code cell, and its errors."""
    text, errors = [], []
    for o in cell.get("outputs", []):
        if o["output_type"] == "stream":
            text.append("".join(o["text"]))
        elif o["output_type"] == "error":
            errors.append(f"{o.get('ename')}: {str(o.get('evalue', ''))[:200]}")
        elif "text/plain" in o.get("data", {}):
            text.append("".join(o["data"]["text/plain"]) + "\n")
    return "".join(text), errors


def sides(text):
    """[(kind, what, side text)] for each side label in the text: kind is 'before' or 'after'."""
    lines, found = text.splitlines(), []
    for i, line in enumerate(lines):
        for kind, pattern in (("before", BEFORE), ("after", AFTER)):
            m = pattern.match(line)
            if m:
                body = []
                for nxt in lines[i + 1:]:
                    if not nxt.startswith("    "):
                        break
                    body.append(nxt.strip())
                found.append((kind, (m.group("what") or "").strip(), " ".join([m.group("rest").strip()] + body).strip()))
                break
    return found


def check(path):
    nb = json.load(open(path))
    problems, heading, pairs = [], "(top)", 0
    for i, cell in enumerate(nb["cells"]):
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            first = source.splitlines()[0] if source else ""
            if first.startswith("#"):
                heading = re.sub(r"\s*<a id=.*$", "", first.lstrip("# "))
            continue
        if cell["cell_type"] != "code":
            continue
        text, errors = output_text(cell)
        where = f"[{i}] {heading}"
        for error in errors:
            problems.append(f"{where}: (d) error output: {error}")
        for line in text.splitlines():
            if re.search("[–—]", line):
                problems.append(f"{where}: (b) a dash: {line.strip()[:100]}")
        letters = sorted({ch for ch in text if unicodedata.category(ch).startswith("L")
                          and not unicodedata.name(ch, "").startswith("LATIN")})
        if letters:
            problems.append(f"{where}: (c) letters from another script: {''.join(letters)}")
        found = sides(text)
        befores = [s for s in found if s[0] == "before"]
        afters = [s for s in found if s[0] == "after"]
        if len(befores) != len(afters):
            problems.append(f"{where}: (a) {len(befores)} before side(s) and {len(afters)} after side(s)")
        for (_, what_b, before), (_, what_a, after) in zip(befores, afters):
            pairs += 1
            if what_b != what_a:
                problems.append(f"{where}: (a) the sides do not match: WITHOUT {what_b} and WITH {what_a}")
            elif plain(before) == plain(after):
                problems.append(f"{where}: (a) both sides print the same text: {before[:100]!r}")
            else:
                ratio = difflib.SequenceMatcher(None, plain(before), plain(after)).ratio()
                if ratio > SIMILAR:
                    problems.append(f"{where}: (a) the sides are {ratio:.0%} alike: {before[:60]!r} | {after[:60]!r}")
    return problems, pairs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    problems, pairs = check(sys.argv[1])
    if problems:
        print("\n".join(problems))
        print(f"\n{len(problems)} problem(s)")
        sys.exit(1)
    print(f"OK: {pairs} before/after pairs differ; no dash, no letter from another script, no error output")
