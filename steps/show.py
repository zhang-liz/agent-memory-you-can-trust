"""Display code for the notebook: a table, the picture of a customer's memory, and the steps of a chat.
Nothing here writes to a graph or changes what the agent does."""
import datetime as dt
import json
import logging
import math
import re
import sys
import textwrap

import matplotlib.pyplot as plt
import networkx as nx

import memory

if "ipykernel" in sys.modules:  # an alarm from the write after a turn is kept in memory.ALARM_LOG; no red log text on a shared screen
    logging.getLogger("memory").addHandler(logging.NullHandler())
    logging.getLogger("memory").propagate = False


def dates(text):
    """Times are stored as epoch milliseconds. Print them as dates."""
    return re.sub(r"\b1\d{12}\b", lambda m: dt.datetime.fromtimestamp(int(m.group()) / 1000).strftime("%b %d"), str(text))


def show(graph, query, params=None):
    """Run a read-only query on one graph and print the rows as a table."""
    result = graph.ro_query(query, params)
    names = [column[1] for column in result.header]
    table([dict(zip(names, row)) for row in result.result_set])


def table(rows):
    """Print rows (a list of dicts) as a small table."""
    if not rows:
        print("(no rows)")
        return
    text = [{k: "" if v is None else dates(v) for k, v in row.items()} for row in rows]
    width = {k: max([len(k)] + [len(row[k]) for row in text]) for k in text[0]}
    for row in [dict(zip(width, width))] + text:
        print("  ".join(row[k].ljust(width[k]) for k in width))


MEMORY_EDGES = """MATCH (a)-[r]->(b) WHERE type(r) IN ['FAMILY', 'WEARS_SIZE', 'LIKES', 'FOR']
                  RETURN a.name, labels(a)[0], type(r), r.role, r.current, r.until, r.thread, b.name, labels(b)[0]"""
COLORS = {"Person": "#ffd6ec", "Size": "#e4e4ff", "Style": "#d9f2e6", "Item": "#fff0c2"}


def picture_of(graph, new=None):
    """The memory edges of one graph as a networkx picture. new: a chat id; its facts are drawn thick."""
    picture = nx.DiGraph()
    for source, source_kind, edge, role, current, until, chat_id, target, target_kind in graph.ro_query(MEMORY_EDGES).result_set:
        ended = current is False
        label = edge + (f" ({role})" if role else "") + (dates(f"\nuntil {until}") if ended else "")
        picture.add_edge(source, target, label=label, color="#b9b9c6" if ended else "#ff66b3",
                         style="dashed" if ended else "solid", width=5 if new and chat_id == new and not ended else 2)
        picture.nodes[source]["kind"], picture.nodes[target]["kind"] = source_kind, target_kind
    return picture


def draw(graph, new=None):
    picture = picture_of(graph, new)
    kind = nx.get_node_attributes(picture, "kind")
    customer = graph.ro_query("MATCH (p:Person {me:true}) RETURN p.name").result_set[0][0]
    own = sorted(set(nx.all_neighbors(picture, customer)))
    near = []                                            # each person, then the facts the customer shares with them
    for person in [n for n in own if kind[n] == "Person"]:
        near += [person] + [n for n in own if n in picture[person] and n not in near]
    near += [n for n in own if n not in near]
    where = {customer: (0, 0)}
    for i, node in enumerate(near):                      # the customer's own facts: a ring around the customer
        angle = 2 * math.pi * i / len(near) + 0.3
        where[node] = (2.5 * math.cos(angle), 2.5 * math.sin(angle))
        far = [n for n in sorted(set(nx.all_neighbors(picture, node))) if n != customer and n not in near]
        for j, other in enumerate(far):                  # a person's gifts and sizes: outside, next to that person
            turn = angle + 0.38 * (j - (len(far) - 1) / 2)
            where[other] = (4.8 * math.cos(turn), 4.8 * math.sin(turn))
    for k, node in enumerate(n for n in picture if n not in where):     # not linked to the customer yet
        where[node] = (-4.4 + 2.4 * k, -5.4)

    plt.figure(figsize=(12.5, 10))
    nx.draw_networkx_nodes(picture, where, node_size=2400, node_color=[COLORS[kind[n]] for n in picture], edgecolors="#1b1b25")
    nx.draw_networkx_labels(picture, where, labels={n: n.replace(" ", "\n") for n in picture}, font_size=11)
    for source, target, e in picture.edges(data=True):
        nx.draw_networkx_edges(picture, where, edgelist=[(source, target)], edge_color=e["color"], style=e["style"],
                               width=e["width"], node_size=2400, arrowsize=24)
    nx.draw_networkx_edge_labels(picture, where, edge_labels=nx.get_edge_attributes(picture, "label"), font_size=11)
    key = [plt.Line2D([], [], marker="o", linestyle="", markersize=16, markerfacecolor=c, markeredgecolor="#1b1b25", label=k) for k, c in COLORS.items()]
    key += [plt.Line2D([], [], color="#ff66b3", linewidth=2, label="true now"), plt.Line2D([], [], color="#ff66b3", linewidth=5, label="new in this chat"),
            plt.Line2D([], [], color="#b9b9c6", linewidth=2, linestyle="dashed", label="ended, kept")]
    plt.legend(handles=key, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=13, labelspacing=1.1)
    plt.margins(0.1)
    plt.axis("off")
    plt.show()


def chat(agent, chat_id, message):
    """Send one customer message to the agent. Print each step of the turn as it happens."""
    def say(label, text=""):
        print(label)
        for line in dates(text).splitlines():
            print(textwrap.fill(line, 96, initial_indent="    ", subsequent_indent="    "))
        print()

    try:
        for step, data in agent.turn(chat_id, message):
            if step == "read memory":
                say("BEFORE THE MESSAGE: read memory", data)
                say("CUSTOMER", message)
            elif step == "tool call":
                name, args = data
                say(f"AGENT calls the tool {name}", ", ".join(f"{k} = {v!r}" for k, v in json.loads(args).items()))
            elif step == "tool result":
                say("TOOL result", data)
            elif step == "reply":
                say("AGENT replies", data)
            elif step == "write memory":
                say("AFTER THE TURN: write memory", "\n".join(memory.promote_report()) or "nothing to write")
    except (Exception, KeyboardInterrupt) as error:
        if str(error).startswith("hard stop"):  # the spend limit in steps/budget.py: a second run stops the same way
            print(f"The model was not called. The spend limit is reached ({error}).\n"
                  "To go on, raise LIMIT_USD in steps/budget.py or delete the ledger file.")
        else:
            print(f"The model did not answer ({type(error).__name__}). Run the cell again.")
