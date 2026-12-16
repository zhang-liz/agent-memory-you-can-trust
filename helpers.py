"""Plumbing for "Sales agent memory on FalkorDB.ipynb".

The memory itself is built in the notebook. This file holds the parts around it:
the model clients, the stored answers used when no model is connected, and the drawings.
"""
import hashlib
import json
import math
import os
import re

import anthropic
import graphviz
import ollama
import pandas as pd
from openai import OpenAI


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

_models = {}


def setup_models(provider, embed_provider, chat_models, embed_models):
    """Remember the models from Settings. Return (USE_LLM, USE_EMBED)."""
    _models.update(provider=provider, embed_provider=embed_provider,
                   chat=chat_models, embed=embed_models)
    use_llm = available(provider)
    use_embed = available(embed_provider)
    _models.update(use_llm=use_llm, use_embed=use_embed)

    if use_llm:
        print(f"Chat model ready: {provider}")
    else:
        print(f"Chat model '{provider}' not found. Using stored sample answers.")
    if use_embed:
        print(f"Embedding model ready: {embed_provider}")
    else:
        print(f"Embedding model '{embed_provider}' not found. Using a simple stand-in.")
    return use_llm, use_embed


def available(provider):
    """Is this provider ready to use?"""
    if provider == "ollama":
        try:
            ollama.list()                 # works only if the Ollama app is running
            return True
        except Exception:
            return False
    if provider == "openai":
        return "OPENAI_API_KEY" in os.environ
    if provider == "anthropic":
        return "ANTHROPIC_API_KEY" in os.environ
    return False


def client(provider):
    """Make the API client for OpenAI or Claude."""
    if provider == "openai":
        return OpenAI()
    return anthropic.Anthropic()


def llm(instructions, message, schema=None):
    """Send instructions and a message to the chosen model. Return its answer.

    If you pass a schema, the answer comes back as a Python dict in that shape.
    """
    provider = _models["provider"]
    model = _models["chat"][provider]

    if provider == "ollama":
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": message},
            ],
            format=schema,                  # the answer must fit this template
            think=False,                    # skip thinking: faster, and not needed here
            options={"temperature": 0},     # less randomness: same note, same answer
        )
        answer = response.message.content

    elif provider == "openai":
        extra = {}
        if schema:
            extra["text"] = {"format": {"type": "json_schema", "name": "output", "schema": schema, "strict": True}}
        response = client("openai").responses.create(model=model, instructions=instructions, input=message, **extra)
        answer = response.output_text

    else:  # anthropic
        extra = {}
        if schema:
            extra["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        response = client("anthropic").messages.create(
            model=model,
            max_tokens=1024,
            system=instructions,
            messages=[{"role": "user", "content": message}],
            **extra,
        )
        answer = response.content[0].text

    if schema:
        return json.loads(answer)           # JSON text -> Python dict
    return answer


def embed(text, kind="document"):
    """Turn text into a list of numbers (a vector) for search by meaning."""
    embed_provider = _models["embed_provider"]
    if _models["use_embed"] and embed_provider == "ollama":
        # nomic-embed-text wants a label in front: search_document for notes, search_query for questions
        response = ollama.embed(model=_models["embed"]["ollama"], input=f"search_{kind}: {text}")
        return response.embeddings[0]

    if _models["use_embed"] and embed_provider == "openai":
        response = client("openai").embeddings.create(model=_models["embed"]["openai"], input=text)
        return response.data[0].embedding

    return stand_in_embedding(text)


def stand_in_embedding(text, size=768):
    """Used only when no embedding model is running: counts words into 768 buckets."""
    vector = [0.0] * size
    for word in re.findall(r"[a-z]+", text.lower()):
        bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % size
        vector[bucket] += 1
    length = math.sqrt(sum(x * x for x in vector)) or 1
    return [x / length for x in vector]


# ---------------------------------------------------------------------------
# Stored answers, used only when no model is connected
# ---------------------------------------------------------------------------

# What the model returns for each note in the notebook
FALLBACK = {
    "a-002": [{"rel": "CHAMPION_OF", "person": "Dana Reyes", "op": "end"},
              {"rel": "CHAMPION_OF", "person": "Sam Lee", "op": "start"},
              {"rel": "WORKS_AT", "person": "Sam Lee", "company": "Northwind", "role": "Director of Data", "op": "start"}],
    "a-003": [{"rel": "WORKS_AT", "person": "Dana Reyes", "company": "Northwind", "op": "end"},
              {"rel": "WORKS_AT", "person": "Dana Reyes", "company": "Brightline", "role": "VP of Sales", "op": "start"}],
    # Step 9 test notes
    "a-test-1": [{"rel": "WORKS_AT", "person": "Ava Stone", "company": "Quarry Labs", "role": "Head of IT", "op": "start"},
                 {"rel": "CHAMPION_OF", "person": "Ava Stone", "op": "start"}],
    "a-test-2": [],
    "a-test-3": [{"rel": "CHAMPION_OF", "person": "Ava Stone", "op": "end"},
                 {"rel": "CHAMPION_OF", "person": "Ben Ortiz", "op": "start"},
                 {"rel": "WORKS_AT", "person": "Ben Ortiz", "company": "Quarry Labs", "role": "IT manager", "op": "start"}],
    "a-test-4": [{"rel": "WORKS_AT", "person": "Ava Stone", "company": "Fernway", "role": "Head of IT", "op": "start"}],
}

# The Cypher the model writes for each question in the notebook
FALLBACK_CYPHER = {
    "Who is the current champion of the Northwind platform deal, and which note says so?": """
        MATCH (person:Person)-[champion:CHAMPION_OF]->(:Deal {name: 'Northwind platform'})
        WHERE champion.valid_until IS NULL
        MATCH (note:Activity {id: champion.source})
        RETURN person.name AS champion, note.date AS said_on, note.text AS proof
        LIMIT 50""",

    "Which people championed a deal we won, and now work at a different company that has an open deal?": """
        MATCH (person:Person)-[:CHAMPION_OF]->(:Deal {outcome: 'won'})-[:FOR]->(old_company:Company)
        MATCH (person)-[job:WORKS_AT]->(new_company:Company)<-[:FOR]-(open_deal:Deal)
        WHERE job.valid_until IS NULL AND open_deal.outcome IS NULL AND new_company <> old_company
        RETURN person.name AS person, old_company.name AS won_with_us_at,
               new_company.name AS now_at, open_deal.name AS open_deal
        LIMIT 50""",

    "Who on our team can get me an intro to someone at Halcyon Health, through a champion of a deal they won who used to work there at the same time?": """
        MATCH (rep:Person {internal: true})-[:OWNS]->(:Deal {outcome: 'won'})<-[:CHAMPION_OF]-(friend:Person)
        MATCH (friend)-[old_job:WORKS_AT]->(:Company {name: 'Halcyon Health'})<-[their_job:WORKS_AT]-(contact:Person)
        WHERE old_job.valid_until IS NOT NULL AND their_job.valid_until IS NULL
          AND their_job.valid_from < old_job.valid_until
        RETURN rep.name AS ask, friend.name AS to_introduce_you_to,
               contact.name AS contact, contact.title AS title
        LIMIT 50""",

    "Which sister companies of our customers have no won deal yet, and who there has talked to us?": """
        MATCH (customer:Company)<-[:FOR]-(:Deal {outcome: 'won'})
        MATCH (customer)-[:PART_OF]->(parent:Company)<-[:PART_OF]-(sister:Company)
        WHERE NOT (sister)<-[:FOR]-(:Deal {outcome: 'won'})
        OPTIONAL MATCH (sister)<-[job:WORKS_AT]-(person:Person)<-[:INVOLVES]-(:Activity)
        WHERE job.valid_until IS NULL
        RETURN customer.name AS customer, parent.name AS group, sister.name AS next_door,
               collect(DISTINCT person.name) AS people_who_talked_to_us
        LIMIT 50""",

    "Which plays have won most often against the competitor that the Brightline platform deal is facing?": """
        MATCH (:Deal {name: 'Brightline platform'})-[facing:COMPARING_WITH]->(rival:Competitor)
        WHERE facing.valid_until IS NULL
        MATCH (play:Play)-[:ON]->(past_deal:Deal)-[:COMPARING_WITH]->(rival)
        WHERE past_deal.outcome IS NOT NULL
        RETURN rival.name AS rival, play.type AS play, count(past_deal) AS tried,
               toInteger(sum(CASE WHEN past_deal.outcome = 'won' THEN 1 ELSE 0 END)) AS won
        ORDER BY won DESC
        LIMIT 50""",

    "Where does Dana Reyes work now, and which note says so? Show the exact words.": """
        MATCH (:Person {name: 'Dana Reyes'})-[job:WORKS_AT]->(company:Company)
        WHERE job.valid_until IS NULL
        MATCH (note:Activity {id: job.source})
        RETURN company.name AS company, note.source AS from_system, note.date AS date, note.text AS exact_words
        LIMIT 50""",

    "Why did the agent send the renewal pricing to Dana Park? Show its reasoning steps and the source notes.": """
        MATCH (decision:Decision)-[:CHOSE]->(:Person {name: 'Dana Park'})
        MATCH (decision)-[:BASED_ON]->(note:Activity)
        RETURN decision.question AS decision, decision.steps AS steps,
               note.date AS source_date, note.text AS source
        LIMIT 50""",
}


# ---------------------------------------------------------------------------
# Drawings
# ---------------------------------------------------------------------------

TEMPORAL_LINK_COLOR = "#d6336c"   # magenta, thick: temporal links (with dates)
STATIC_LINK_COLOR = "#adb5bd"     # light grey, dashed: static links (no dates)
NODE_COLOR = "#e7f0ff"            # light blue
NEW_NODE_COLOR = "#ffd43b"        # yellow: new in this step
RED = "#d93025"
BLUE = "#1c7ed6"
GREY = "#adb5bd"
PALE_RED = "#fde2e1"
PALE_GREY = "#f4f4f4"

_graph = {}


def use_graph(graph):
    """The graph the drawings read from."""
    _graph["main"] = graph


def _table(cypher):
    result = _graph["main"].ro_query(cypher, timeout=5000)
    return pd.DataFrame(result.result_set, columns=[column[1] for column in result.header])


def draw_schema(title, new=()):
    """Draw the shape of the graph right now, with this step's new labels in yellow."""
    picture = graphviz.Digraph()
    picture.attr(label=title, labelloc="t", rankdir="LR", fontname="Helvetica")
    picture.attr("node", shape="box", style="rounded,filled", fontname="Helvetica")
    picture.attr("edge", fontname="Helvetica", fontsize="10")

    # One box per node label. Labels that are new in this step are yellow.
    node_labels = _table("MATCH (n) RETURN DISTINCT labels(n)[0] AS node_label")
    for node_label in node_labels["node_label"]:
        if node_label in new:
            picture.node(node_label, fillcolor=NEW_NODE_COLOR)
        else:
            picture.node(node_label, fillcolor=NODE_COLOR)

    # One arrow per link type. Temporal links are thick magenta, static links dashed grey.
    link_types = _table("""MATCH (a)-[r]->(b)
                      RETURN DISTINCT labels(a)[0] AS from_label, type(r) AS link_type, labels(b)[0] AS to_label,
                                      r.valid_from IS NOT NULL AS temporal""")
    for row in link_types.itertuples():
        if row.temporal:
            picture.edge(row.from_label, row.to_label, label=row.link_type, color=TEMPORAL_LINK_COLOR,
                         fontcolor=TEMPORAL_LINK_COLOR, penwidth="2.5")
        else:
            picture.edge(row.from_label, row.to_label, label=row.link_type, color=STATIC_LINK_COLOR, style="dashed")

    return picture


def draw_trace(bad_note):
    """Draw every decision and what it relied on. The bad note, and what it touched, are red."""
    rows = _table("""
        MATCH (x:Decision)-[r:CHOSE|BASED_ON]->(n)
        RETURN x.id AS decision_id, x.question AS question, x.answer AS answer,
               x.needs_review AS needs_review, type(r) AS link,
               n.id AS target_id, coalesce(n.name, n.title, n.kind + ', ' + n.date) AS target
    """)
    picture = graphviz.Digraph()
    picture.attr(rankdir="BT", fontname="Helvetica")
    picture.attr("node", shape="box", style="rounded,filled", fontname="Helvetica", fontsize="11")
    picture.attr("edge", fontname="Helvetica", fontsize="9")

    for row in rows.itertuples():
        # The decision: a red border if it needs review
        border = RED if row.needs_review == True else BLUE
        picture.node(row.decision_id, f"{row.question}\n→ {row.answer}",
                     fillcolor=NODE_COLOR, color=border, penwidth="2")

        # What it chose or relied on: red if it is the bad note
        if row.target_id == bad_note:
            picture.node(row.target_id, row.target, fillcolor=PALE_RED, color=RED)
            picture.edge(row.decision_id, row.target_id, label=row.link, color=RED)
        else:
            picture.node(row.target_id, row.target, fillcolor=PALE_GREY, color=GREY)
            picture.edge(row.decision_id, row.target_id, label=row.link, color=GREY)

    return picture
