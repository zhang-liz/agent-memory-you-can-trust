"""Make the notebook's pictures: one big picture of what we build, and one "where we are" picture per part.

Pure Python: it writes SVG text. No network, no paid tools. The files go to docs/diagrams/.

    python3 scripts/make_diagrams.py              # SVG files only
    uv run --no-project --with resvg-py python scripts/make_diagrams.py   # SVG and PNG copies

To change a name, edit LABELS. To change what a part lights up, edit PARTS (webinar.ipynb, part_N) or
LIVE_PARTS (webinar-live.ipynb, live_part_N).
Colors and fonts follow the FalkorDB deck style (dark background, pink #FF66B3 for the key thing).
Every picture is shown at 900 px wide (DISPLAY_WIDTH), so its smallest text is 16 px on screen.
"""
import os
import re
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
LOGO = os.path.join(HERE, "assets", "falkordb_logo_white.svg")   # the white FalkorDB logo from the slide repo
OUT = os.path.join(os.path.dirname(HERE), "docs", "diagrams")
DISPLAY_WIDTH = 900             # the width the notebook shows each picture at: 1 unit is 1 px

# colors (deck style: ink background, pink key color)
BG0, BG1 = "#1B1C22", "#0E0F12"
CARD, FRAME = "#24252D", "#1C1D24"
LINE, MUTED = "#4A4B57", "#A3A3AF"
TEXT, PINK, INK = "#F4F2EE", "#FF66B3", "#15151A"
FONT = "Poppins, 'Helvetica Neue', Arial, sans-serif"
TITLE_FONT = "Graphtify, Poppins, 'Arial Black', sans-serif"

W, H = 900, 640                 # the picture's own units, shown at DISPLAY_WIDTH
ROWS = (190, 320, 450)          # the three rows: read, stage, write

# Every label on the picture. Edit here when a name changes.
LABELS = {
    "title": ("What we ", "build"),
    "customer": ("Customer", ["message in,", "reply out"]),
    "agent": ("Agent loop", "one turn per message"),
    "s1": ("Read memory", "before the turn"),
    "s2": ("Model + tools", "during the turn"),
    "s3": ("Write memory", "after the turn"),
    "checks": ("Checks", "keep memory true"),
    "c1": ("Logins", ["one customer,", "read only"]),
    "c2": ("Quote check", ["her own words,", "then stage"]),
    "c3": ("Promote", ["staged facts", "that pass"]),
    "graph": ("Customer graph", "one per customer"),
    "chats": ("Chats", "every message"),
    "facts": ("Facts", ["her own words,", "dates, history"]),
    "indexes": ("Indexes", "keyword, meaning"),
    "catalog": ("Store catalog", "one shared graph"),
    "read": "read", "stage": "stage", "write": "write",
}

# What each notebook part builds or uses. Ids: customer, msg, agent, s1, s2, s3, flow, checks, c1, c2, c3,
# db, graph, chats, facts, indexes, catalog, and the arrows read, stage, write.
PARTS = {
    1: ("Set up FalkorDB", ["db", "graph", "facts", "catalog", "c1"]),
    2: ("Build the agent", ["s1", "s2", "s3", "flow", "c2", "c3", "chats", "facts", "read", "stage", "write"]),
    3: ("Use the memory", ["customer", "msg", "s1", "s2", "s3", "flow", "facts", "chats", "read", "stage", "write"]),
    4: ("What to remember", ["s1", "s2", "c2", "c3", "chats", "facts", "indexes", "stage"]),
    5: ("When to read and write", ["s1", "s2", "s3", "flow", "c3", "chats", "indexes", "catalog", "read", "write"]),
    6: ("How to store and find", ["graph", "facts", "indexes", "catalog", "read"]),
    7: ("How to trust it", ["s2", "c1", "c2", "c3", "graph"]),
    8: ("What to take to your own agent", None),    # None: the whole picture lit
}

# The live notebook (webinar-live.ipynb): six parts, each led by a question; the label is the question.
LIVE_PARTS = {
    1: ("Where does each customer's memory live?", ["db", "graph", "facts", "catalog", "c1"]),
    2: ("How does the agent read and write memory?", ["s1", "s2", "s3", "flow", "c2", "c3", "chats", "facts", "read", "stage", "write"]),
    3: ("Does it remember, across chats and when a fact changes?",
        ["customer", "msg", "s1", "s2", "s3", "flow", "c2", "c3", "facts", "chats", "read", "stage", "write"]),
    4: ("How does it find the right fact?", ["s2", "graph", "facts", "indexes", "catalog", "read"]),
    5: ("How do we keep the prompt small?", ["s1", "s2", "graph", "catalog", "read"]),
    6: ("Can we trust what it remembers?", ["s2", "c1", "c2", "c3", "graph"]),
}

ALL = ["customer", "msg", "agent", "s1", "s2", "s3", "flow", "checks", "c1", "c2", "c3", "db", "graph",
       "chats", "facts", "indexes", "catalog", "read", "stage", "write"]
CHILDREN = {"agent": ["s1", "s2", "s3", "flow"], "checks": ["c1", "c2", "c3"],
            "db": ["graph", "chats", "facts", "indexes", "catalog"], "graph": ["chats", "facts"]}


class Pic:
    def __init__(self, lit=None):
        self.lit = lit              # None: the big picture, nothing dimmed
        self.out = []

    def state(self, key):
        """'on' (this part, pink), 'near' (holds a lit part), 'off' (dimmed) or 'all' (big picture)."""
        if self.lit is None:
            return "all"
        if key in self.lit:
            return "on"
        if any(c in self.lit for c in CHILDREN.get(key, [])):
            return "near"
        return "off"

    def opacity(self, key):
        return {"all": 1, "on": 1, "near": 0.6, "off": 0.28}[self.state(key)]

    def add(self, s):
        self.out.append(s)

    def group(self, key, body):
        self.add(f'<g id="{key}" opacity="{self.opacity(key)}">{body}</g>')


def text(x, y, s, size=16, weight=400, fill=TEXT, anchor="start", family=FONT):
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>')


def lines(x, y, subs, size=16, step=20, anchor="start"):
    subs = [subs] if isinstance(subs, str) else subs
    return "".join(text(x, y + i * step, s, size, 400, MUTED, anchor) for i, s in enumerate(subs))


def rect(x, y, w, h, fill=CARD, stroke=LINE, sw=1.5, rx=14, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'


def box_style(pic, key):
    """Fill, stroke and stroke width for a box: pink when this part builds it."""
    if pic.state(key) == "on":
        return "#3A2433", PINK, 3
    return CARD, LINE, 1.5


def arrow(x1, y1, x2, y2, color, sw=3, dash=None):
    """A straight arrow from (x1, y1) to (x2, y2), the head at the end."""
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    hl, hw = 11, 6.5
    bx, by = x2 - hl * math.cos(a), y2 - hl * math.sin(a)
    px, py = -math.sin(a) * hw, math.cos(a) * hw
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{color}" stroke-width="{sw}"{d}/>'
            f'<path d="M{x2},{y2} L{bx + px:.1f},{by + py:.1f} L{bx - px:.1f},{by - py:.1f} Z" fill="{color}"/>')


def logo(x, y, width):
    """The white FalkorDB logo, from the file on disk. Falls back to the name in text."""
    if not os.path.exists(LOGO):
        return text(x + width / 2, y + 28, "FalkorDB", 22, 700, TEXT, "middle")
    src = open(LOGO, encoding="utf-8").read()
    vb = re.search(r'viewBox="([^"]+)"', src).group(1)
    _, _, vw, vh = map(float, vb.split())
    inner = re.sub(r"^.*?<svg[^>]*>", "", src, flags=re.S).rsplit("</svg>", 1)[0]
    h = width * vh / vw
    return f'<svg x="{x}" y="{y}" width="{width}" height="{h:.1f}" viewBox="{vb}">{inner}</svg>'


def step_box(pic, key, x, y, w, h, num=None):
    title, subs = LABELS[key]
    fill, stroke, sw = box_style(pic, key)
    subs = [subs] if isinstance(subs, str) else subs
    cy = y + h / 2
    ty = cy - 10 * len(subs) + 6          # title baseline: the title and its lines centred in the box
    tx = x + 16
    body = rect(x, y, w, h, fill, stroke, sw, 12)
    if num is not None:
        body += f'<circle cx="{x + 26}" cy="{cy}" r="14" fill="{PINK}"/>'
        body += text(x + 26, cy + 5.5, str(num), 16, 700, INK, "middle")
        tx = x + 50
    body += text(tx, ty, title, 18, 700)
    body += lines(tx, ty + 22, subs)
    pic.group(key, body)


def frame(pic, key, x, y, w, h, dash=None):
    fill, stroke, sw = (FRAME, PINK, 3) if pic.state(key) == "on" else (FRAME, LINE, 1.5)
    title, sub = LABELS[key]
    pic.group(key, rect(x, y, w, h, fill, stroke, sw, 18, dash) +
              text(x + 18, y + 30, title, 20, 700) + text(x + 18, y + 51, sub, 16, 400, MUTED))


def draw(lit=None, label=None):
    pic = Pic(lit)
    r1, r2, r3 = ROWS
    pic.add(f'<defs><radialGradient id="bg" cx="50%" cy="35%" r="80%"><stop offset="0" stop-color="{BG0}"/>'
            f'<stop offset="1" stop-color="{BG1}"/></radialGradient></defs>')
    pic.add(f'<rect width="{W}" height="{H}" fill="url(#bg)"/>')

    # the title, or the part label
    if label is None:
        a, b = LABELS["title"]
        pic.add(f'<text x="30" y="56" font-family="{TITLE_FONT}" font-size="32" font-weight="900" fill="{TEXT}" '
                f'letter-spacing="1">{escape(a.upper())}<tspan fill="{PINK}">{escape(b.upper())}</tspan></text>')
    else:
        size = 28 if len(label) <= 46 else 22          # a long question gets a smaller font, to fit the width
        pic.add(f'<rect x="24" y="22" width="{round(len(label) * (17 if size == 28 else 13.5)) + 36}" height="48" rx="24" fill="{PINK}"/>')
        pic.add(text(42, 46 + size // 3, label, size, 700, INK))

    # the customer
    title, subs = LABELS["customer"]
    cx, cy = 62, r2
    body = (f'<circle cx="{cx}" cy="{cy}" r="34" fill="{CARD}" stroke="{PINK if pic.state("customer") == "on" else TEXT}" stroke-width="2.5"/>'
            f'<circle cx="{cx}" cy="{cy - 9}" r="9" fill="none" stroke="{TEXT}" stroke-width="2.5"/>'
            f'<path d="M{cx - 16},{cy + 18} a16,14 0 0 1 32,0" fill="none" stroke="{TEXT}" stroke-width="2.5"/>')
    body += text(cx, cy + 62, title, 18, 700, TEXT, "middle") + lines(cx, cy + 84, subs, anchor="middle")
    pic.group("customer", body)
    mc = PINK if pic.state("msg") == "on" else TEXT
    pic.group("msg", arrow(100, r2 - 14, 148, r2 - 14, mc, 2.5) + arrow(148, r2 + 14, 100, r2 + 14, mc, 2.5))

    # the agent loop: three steps
    frame(pic, "agent", 150, 84, 250, 436)
    for i, (key, ry) in enumerate(zip(("s1", "s2", "s3"), ROWS)):
        step_box(pic, key, 166, ry - 42, 218, 84, i + 1)
    pic.group("flow", arrow(275, r1 + 44, 275, r2 - 44, MUTED, 2.5) + arrow(275, r2 + 44, 275, r3 - 44, MUTED, 2.5))

    # the checks
    frame(pic, "checks", 436, 84, 186, 436)
    for key, ry in zip(("c1", "c2", "c3"), ROWS):
        step_box(pic, key, 450, ry - 42, 158, 84)

    # FalkorDB: a cylinder with one graph per customer, the indexes and the shared catalog
    dx, dw, top, bot = 676, 214, 96, 610
    on = pic.state("db") == "on"
    st, sw = (PINK, 3) if on else ("#6B6C78", 2)
    cyl = (f'<path d="M{dx},{top} V{bot} A{dw / 2},16 0 0 0 {dx + dw},{bot} V{top}" fill="{FRAME}" stroke="{st}" stroke-width="{sw}"/>'
           f'<ellipse cx="{dx + dw / 2}" cy="{top}" rx="{dw / 2}" ry="16" fill="#2C2D36" stroke="{st}" stroke-width="{sw}"/>')
    pic.group("db", cyl + logo(dx + (dw - 140) / 2, top + 12, 140))

    gx, gw, gy, gh = 690, 172, 170, 312
    fill, stroke, sw = box_style(pic, "graph")
    back = "".join(rect(gx + o, gy - o, gw, gh, CARD, LINE, 1.5, 14) for o in (12, 6))   # more customers behind
    title, sub = LABELS["graph"]
    head = text(gx + 14, gy + 28, title, 17, 700) + text(gx + 14, gy + 49, sub, 16, 400, MUTED)
    pic.group("graph", back + rect(gx, gy, gw, gh, fill, stroke, sw, 14) + head)
    # rows inside the customer's graph
    t, s = LABELS["chats"]
    f, k, w = box_style(pic, "chats")
    pic.group("chats", rect(gx + 10, gy + 64, gw - 20, 66, f, k, w, 10) +
              text(gx + 22, gy + 92, t, 17, 700) + text(gx + 22, gy + 114, s, 16, 400, MUTED))
    t, s = LABELS["facts"]
    fy = gy + 140
    pts = ((gx + 36, fy + 112), (gx + 84, fy + 142), (gx + 132, fy + 108))
    glyph = "".join(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}" stroke="{PINK}" stroke-width="3"/>'
                    for a, b in zip(pts, pts[1:]))
    glyph += "".join(f'<circle cx="{x}" cy="{y}" r="8" fill="{TEXT}"/>' for x, y in pts)
    f, k, w = box_style(pic, "facts")
    pic.group("facts", rect(gx + 10, fy, gw - 20, 162, f, k, w, 10) + glyph +
              text(gx + 22, fy + 30, t, 17, 700) + lines(gx + 22, fy + 54, s))
    # the indexes and the catalog
    for key, y in (("indexes", 494), ("catalog", 556)):
        t, s = LABELS[key]
        f, k, w = box_style(pic, key)
        pic.group(key, rect(gx, y, gw, 54, f, k, w, 12) + text(gx + 14, y + 23, t, 17, 700) +
                  text(gx + 14, y + 44, s, 16, 400, MUTED))

    # the arrows: every read and write of memory passes a check, and every write goes to the customer's graph
    def mem(key):
        return PINK if pic.state(key) in ("on", "all") else MUTED
    pic.group("read", arrow(gx, r1, 608 + 2, r1, mem("read")) + arrow(450, r1, 384 + 2, r1, mem("read")) +
              text(649, r1 - 10, LABELS["read"], 16, 600, mem("read"), "middle"))
    pic.group("stage", arrow(384, r2, 450 - 2, r2, mem("stage")) +
              arrow(608, r2, gx - 2, r2, mem("stage"), 3, "7 5") +
              text(649, r2 - 10, LABELS["stage"], 16, 600, mem("stage"), "middle"))
    pic.group("write", arrow(384, r3, 450 - 2, r3, mem("write")) + arrow(608, r3, gx - 2, r3, mem("write")) +
              text(649, r3 - 10, LABELS["write"], 16, 600, mem("write"), "middle"))

    # a short key, on the big picture only
    if lit is None:
        ky = 566
        pic.add(arrow(40, ky, 92, ky, PINK) + text(104, ky + 6, "memory: read, then write", 16, 400, MUTED))
        pic.add(arrow(40, ky + 34, 92, ky + 34, PINK, 3, "7 5") + text(104, ky + 40, "staged: not memory yet", 16, 400, MUTED))
        pic.add(text(400, ky + 6, "Every write goes to the", 16, 400, MUTED))
        pic.add(text(400, ky + 28, "customer's own graph.", 16, 400, MUTED))
    return pic


def svg(pic, width):
    height = round(width * H / W)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {W} {H}" '
            f'role="img">\n' + "\n".join(pic.out) + "\n</svg>\n")


def png(svg_text, path, width):
    """A PNG copy, if resvg-py is installed (uv run --no-project --with resvg-py python scripts/make_diagrams.py)."""
    try:
        import resvg_py
    except ImportError:
        return False
    fonts = [d for d in (os.path.expanduser("~/Library/Fonts"),) if os.path.isdir(d)]   # Poppins and Graphtify live here
    data = resvg_py.svg_to_bytes(svg_string=svg_text, width=width, font_dirs=fonts)
    with open(path, "wb") as f:
        f.write(bytes(data))
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [("big_picture", draw())]
    for n, (title, lit) in PARTS.items():
        lit = ALL if lit is None else lit
        jobs.append((f"part_{n}", draw(lit, f"Part {n}: {title}")))
    for n, (title, lit) in LIVE_PARTS.items():
        jobs.append((f"live_part_{n}", draw(lit, f"{n}. {title}")))
    made_png = False
    for name, pic in jobs:
        text_svg = svg(pic, DISPLAY_WIDTH)
        with open(os.path.join(OUT, name + ".svg"), "w", encoding="utf-8") as f:
            f.write(text_svg)
        made_png = png(text_svg, os.path.join(OUT, name + ".png"), DISPLAY_WIDTH * 2) or made_png
    print(f"wrote {len(jobs)} SVG files to docs/diagrams" + (" and PNG copies (2x)" if made_png else "; no PNG (resvg-py not installed)"))


if __name__ == "__main__":
    main()
