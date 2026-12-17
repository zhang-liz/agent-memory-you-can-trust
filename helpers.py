"""Plumbing for "memory-for-long-running-agents.ipynb".

The memory itself is built in the notebook. This file holds the parts around it:
the model clients, the stored answers used when no model is connected, and the drawings.
"""
import datetime
import hashlib
import json
import math
import os
import re

import anthropic
import ollama
import pandas as pd
from falkordb import FalkorDB
from openai import OpenAI
from pathlib import Path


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
        print(f"Chat model ready: {provider}. Its answers are saved to {SAVED_ANSWERS_FILE.name}.")
    else:
        saved = _load_saved_answers()
        if saved:
            print(f"Chat model '{provider}' not found. Reusing answers saved from a real run "
                  f"({saved.get('model')}, {saved.get('date')}).")
        else:
            print(f"Chat model '{provider}' not found. Using hand-written sample answers.")
    if use_embed:
        print(f"Embedding model ready: {embed_provider}")
    else:
        print(f"Embedding model '{embed_provider}' not found. Using a simple stand-in.")
    return use_llm, use_embed


# Real model answers are saved here, so a run without a model can reuse them
SAVED_ANSWERS_FILE = Path(__file__).with_name("saved_answers.json")


def _load_saved_answers():
    if SAVED_ANSWERS_FILE.exists():
        return json.loads(SAVED_ANSWERS_FILE.read_text())
    return {}


def _answer_name(instructions, message):
    """A short name for one model call, made from its instructions and message.
    The same call always gets the same name, so a saved answer can be found again."""
    return hashlib.sha1((instructions + "\n\n" + message).encode()).hexdigest()[:16]


def _save_answer(instructions, message, answer):
    """Save one real model answer, so a run without a model can reuse it."""
    saved = _load_saved_answers()
    saved.setdefault("answers", {})[_answer_name(instructions, message)] = answer
    saved["model"] = _models["chat"][_models["provider"]]
    saved["date"] = datetime.date.today().isoformat()
    SAVED_ANSWERS_FILE.write_text(json.dumps(saved, indent=2))


def _answer_without_model(instructions, message, schema):
    """No model connected: reuse a saved real answer, or a hand-written sample."""
    saved = _load_saved_answers().get("answers", {})
    name = _answer_name(instructions, message)
    if name in saved:
        return saved[name]

    # Hand-written samples. The schema says which kind of answer is wanted;
    # each sample is found by a piece of text that is in the message.
    if schema:
        kind = list(schema["properties"])[0]          # "facts", "decisions" or "cypher"
    else:
        kind = None                                   # a plain text answer
    samples = {"facts": FALLBACK, "decisions": FALLBACK_COMPARE,
               "cypher": FALLBACK_CYPHER, None: FALLBACK_ANSWERS}.get(kind, {})
    for clue, sample in samples.items():
        if clue in message:
            if kind:
                return {kind: sample}
            return sample
    if schema:                        # nothing saved: an empty answer in the right shape
        return {key: [] if spec.get("type") == "array" else "" for key, spec in schema["properties"].items()}
    return "(No model connected, and no saved answer yet. Run once with a model to save one.)"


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


KEY_NAMES = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
DOCKER_COMMAND = "docker run -p 6379:6379 -p 3000:3000 -it --rm falkordb/falkordb:latest"


def check_ready(provider, falkordb_host, falkordb_port, chat_models, embed_models):
    """Check everything the notebook needs before it starts. Stop with a fix if something is wrong."""
    problems = []

    # 1. FalkorDB is running and answers
    try:
        FalkorDB(host=falkordb_host, port=falkordb_port).connection.ping()
        print(f"OK    FalkorDB answers at {falkordb_host}:{falkordb_port}")
    except Exception as error:
        problems.append(f"FalkorDB does not answer at {falkordb_host}:{falkordb_port} ({error}).\n"
                        f"      Start it in a terminal: {DOCKER_COMMAND}")

    # 2. The chat model you picked
    if provider in KEY_NAMES:
        key_name = KEY_NAMES[provider]
        if key_name not in os.environ:
            if _load_saved_answers():
                print(f"OK    No {key_name}: the notebook reuses answers saved from a real run")
            else:
                print(f"OK    No {key_name}: the notebook uses sample answers instead of {provider}")
        else:
            try:
                client(provider).models.list()       # free: lists models, makes no answer
                print(f"OK    Your {key_name} works")
            except Exception as error:
                del os.environ[key_name]             # so the key box appears again
                problems.append(f"{provider} refused your {key_name} ({type(error).__name__}).\n"
                                f"      Run the API key cell again and paste a working key, or press Enter to skip.")
    elif provider == "ollama":
        try:
            pulled = [model.model for model in ollama.list().models]
            print("OK    Ollama is running")
            for model in (chat_models["ollama"], embed_models["ollama"]):
                if any(name.split(":latest")[0] == model.split(":latest")[0] for name in pulled):
                    print(f"OK    Ollama has {model}")
                else:
                    problems.append(f"Ollama does not have {model}. In a terminal: ollama pull {model}")
        except Exception:
            problems.append("Ollama is not running. Open the Ollama app (https://ollama.com), then run this cell again.")
    else:
        problems.append(f'PROVIDER is "{provider}". Use "openai", "anthropic" or "ollama".')

    if problems:
        message = "\n".join(f"FIX   {problem}" for problem in problems)
        raise RuntimeError("Not ready yet. Fix these, then run this cell again:\n" + message)
    print("Everything is ready.")


def client(provider):
    """Make the API client for OpenAI or Claude."""
    if provider == "openai":
        return OpenAI()
    return anthropic.Anthropic()


def llm(instructions, message, schema=None):
    """Send instructions and a message to the chosen model. Return its answer.

    If you pass a schema, the answer comes back as a Python dict in that shape.
    Real answers are saved to saved_answers.json, and a run without a model reuses them.
    """
    if not _models["use_llm"]:
        return _answer_without_model(instructions, message, schema)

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
        answer = json.loads(answer)         # JSON text -> Python dict
    _save_answer(instructions, message, answer)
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
# Hand-written sample answers. Used only when no model is connected and no real
# run has been saved yet. Answers from a real run (saved_answers.json) replace them.
# ---------------------------------------------------------------------------

# What the model returns for each note in the notebook, found by a piece of the note's text
FALLBACK = {
    # The Dec 1 call says "from today", so the date is the note's date
    "Dana Reyes is handing the project to Sam Lee": [{"link": "POC_FOR", "person": "Dana Reyes", "company": None, "role": None, "change": "end", "date": "2026-12-01"},
              {"link": "POC_FOR", "person": "Sam Lee", "company": None, "role": None, "change": "start", "date": "2026-12-01"},
              {"link": "WORKS_AT", "person": "Sam Lee", "company": "Northwind", "role": "Director of Data", "change": "start", "date": "2026-12-01"}],
    # The Dec 10 email doesn't say when, so date is empty
    "Dana Reyes has joined Brightline as VP of Sales.": [{"link": "WORKS_AT", "person": "Dana Reyes", "company": "Northwind", "role": None, "change": "end", "date": None},
              {"link": "WORKS_AT", "person": "Dana Reyes", "company": "Brightline", "role": "VP of Sales", "change": "start", "date": None}],
    # Step 9 test notes
    "Kickoff with Ava Stone, Head of IT at Quarry Labs.": [{"link": "WORKS_AT", "person": "Ava Stone", "company": "Quarry Labs", "role": "Head of IT", "change": "start", "date": None},
                 {"link": "POC_FOR", "person": "Ava Stone", "company": None, "role": None, "change": "start", "date": None}],
    "Ava pushed again for a two-week pilot.": [],
    "Ben Ortiz will take over the project from Ava Stone.": [{"link": "POC_FOR", "person": "Ava Stone", "company": None, "role": None, "change": "end", "date": None},
                 {"link": "POC_FOR", "person": "Ben Ortiz", "company": None, "role": None, "change": "start", "date": None},
                 {"link": "WORKS_AT", "person": "Ben Ortiz", "company": "Quarry Labs", "role": "IT manager", "change": "start", "date": None}],
    "Ava Stone emailed from her new Fernway address": [{"link": "WORKS_AT", "person": "Ava Stone", "company": "Fernway", "role": "Head of IT", "change": "start", "date": None}],
}

# The Cypher the model writes for each question in the notebook
# What the agent says for each question asked with ask()
FALLBACK_ANSWERS = {
    "Who should I talk to at Northwind about the renewal?":
        "Talk to Sam Lee, Director of Data at Northwind. He took over as our point of contact "
        "on 2026-12-01, when Dana Reyes handed the project to him (call note, 2026-12-01).",
}

# Hand-written decisions for the compare step, found by the note's list of new facts.
# The labels point into the "new facts" (N1, N2, ...) and "in memory now" (M1, M2, ...) lists the model is shown.
FALLBACK_COMPARE = {
    # Memory: M1 Dana Reyes POC_FOR Northwind platform, M2 Dana Reyes WORKS_AT Northwind
    "N1. Dana Reyes POC_FOR Northwind platform (end)\nN2. Sam Lee POC_FOR Northwind platform (start)\nN3. Sam Lee WORKS_AT Northwind (start)":
        [{"fact": "N1", "outcome": "replaces", "old_facts": ["M1"]},    # Dana steps down
         {"fact": "N2", "outcome": "replaces", "old_facts": ["M1"]},    # Sam takes over
         {"fact": "N3", "outcome": "new", "old_facts": []}],            # Sam works at Northwind
    # Memory: M1 Dana Reyes WORKS_AT Northwind
    "N1. Dana Reyes WORKS_AT Northwind (end)\nN2. Dana Reyes WORKS_AT Brightline (start)":
        [{"fact": "N1", "outcome": "replaces", "old_facts": ["M1"]},
         {"fact": "N2", "outcome": "replaces", "old_facts": ["M1"]}],
    # Step 9 test notes
    "N1. Ava Stone WORKS_AT Quarry Labs (start)\nN2. Ava Stone POC_FOR Quarry platform (start)":
        [{"fact": "N1", "outcome": "new", "old_facts": []},
         {"fact": "N2", "outcome": "new", "old_facts": []}],
    # Memory: M1 Ava Stone POC_FOR Quarry platform, M2 Ava Stone WORKS_AT Quarry Labs
    "N1. Ava Stone POC_FOR Quarry platform (end)\nN2. Ben Ortiz POC_FOR Quarry platform (start)\nN3. Ben Ortiz WORKS_AT Quarry Labs (start)":
        [{"fact": "N1", "outcome": "replaces", "old_facts": ["M1"]},
         {"fact": "N2", "outcome": "replaces", "old_facts": ["M1"]},
         {"fact": "N3", "outcome": "new", "old_facts": []}],
    # Memory: M1 Ava Stone WORKS_AT Quarry Labs, M2 Ben Ortiz POC_FOR Quarry platform
    "N1. Ava Stone WORKS_AT Fernway (start)":
        [{"fact": "N1", "outcome": "replaces", "old_facts": ["M1"]}],
}

FALLBACK_CYPHER = {
    "Who is the current point of contact for the Northwind platform deal, and which note says so?": """
        MATCH (person:Person)-[contact:POC_FOR]->(:Deal {name: 'Northwind platform'})
        WHERE contact.valid_until IS NULL
        MATCH (note:Activity {id: contact.source})
        RETURN person.name AS point_of_contact, note.date AS said_on, note.text AS proof
        LIMIT 50""",

    "Which people were our point of contact on a deal we won, and now work at a different company that has an open deal?": """
        MATCH (person:Person)-[:POC_FOR]->(:Deal {outcome: 'won'})-[:FOR]->(old_company:Company)
        MATCH (person)-[job:WORKS_AT]->(new_company:Company)<-[:FOR]-(open_deal:Deal)
        WHERE job.valid_until IS NULL AND open_deal.outcome IS NULL AND new_company <> old_company
        RETURN person.name AS person, old_company.name AS won_with_us_at,
               new_company.name AS now_at, open_deal.name AS open_deal
        LIMIT 50""",

    "Who on our team can get me an intro to someone at Halcyon Health, through the point of contact on a deal they won who used to work there at the same time?": """
        MATCH (rep:Person {internal: true})-[:OWNS]->(:Deal {outcome: 'won'})<-[:POC_FOR]-(friend:Person)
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
# Plumbing for the compare step (1.4, Move 5)
# ---------------------------------------------------------------------------

# The template for the model's answer: one decision per new fact
COMPARE_SCHEMA = {
    "type": "object",
    "properties": {"decisions": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "fact": {"type": "string"},                                   # like "N2"
            "outcome": {"type": "string", "enum": ["new", "replaces", "already_known"]},
            "old_facts": {"type": "array", "items": {"type": "string"}},  # like ["M1"]
        },
        "required": ["fact", "outcome", "old_facts"],
        "additionalProperties": False,
    }}},
    "required": ["decisions"],
    "additionalProperties": False,
}


def label_new_facts(facts):
    """Give each new fact a label: N1, N2, N3, ... (N for new)."""
    labeled = {}
    number = 1
    for fact in facts:
        labeled[f"N{number}"] = fact
        number += 1
    return labeled


def list_new_facts(note, new_facts):
    """The new facts from the note, one per line: N1, N2, ..."""
    text = ""
    for label, fact in new_facts.items():
        if fact["link"] == "POC_FOR":
            points_at = note["deal_name"]     # a point of contact points at the note's deal
        else:
            points_at = fact["company"]       # a job points at a company
        text += f'{label}. {fact["person"]} {fact["link"]} {points_at} ({fact["change"]})\n'
    return text


def list_memory_facts(existing):
    """The facts in memory now (from Move 4), one per line: M1, M2, ..."""
    if existing.empty:
        return "(nothing)\n"
    text = ""
    for label, row in existing.iterrows():
        text += f'{label}. {row["person"]} {row["link"]} {row["target"]}, since {row["since"]}\n'
    return text


# ---------------------------------------------------------------------------
# Drawings
# ---------------------------------------------------------------------------

_graph = {}


def use_graph(graph):
    """The graph that read_table() and the drawings read from."""
    _graph["main"] = graph


def read_table(cypher, **params):
    """Run a read-only query and return the result as a table."""
    # ro_query = read-only, so the query can never change the graph.
    # timeout=5000 = give up if the query runs longer than 5 seconds.
    result = _graph["main"].ro_query(cypher, params, timeout=5000)

    # The result has the rows, and the column titles (the second item of each header entry).
    column_titles = []
    for column in result.header:
        column_titles.append(column[1])
    return pd.DataFrame(result.result_set, columns=column_titles)


# Words that would change the graph
WRITE_WORDS = ["CREATE", "MERGE", "SET", "DELETE", "REMOVE", "DROP", "FOREACH", "LOAD"]


def check_cypher(cypher):
    """Stop a model-written query before it runs if it is unsafe or clearly wrong.
    The query also runs read-only (read_table), so this is an early check with a clear message."""
    # 1. No writes
    for word in WRITE_WORDS:
        if re.search(rf"\b{word}\b", cypher, re.IGNORECASE):
            raise ValueError(f"The query tries to change the graph ({word}).")

    # 2. Only node and link names that exist in our graph, like :Person or :WORKS_AT
    node_labels = read_table("CALL db.labels() YIELD label RETURN label")["label"]
    link_types = read_table("CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType")["relationshipType"]
    known = set(node_labels) | set(link_types)
    used = set(re.findall(r"[:|]\s*([A-Z][A-Za-z_]*)", cypher))
    unknown = used - known
    if unknown:
        raise ValueError(f"Unknown node or link names: {sorted(unknown)}")

    # 3. Valid syntax: FalkorDB plans the query without running it
    _graph["main"].explain(cypher)



# ---------------------------------------------------------------------------
# Drawings (plain SVG, in the same style as the design doc)
# ---------------------------------------------------------------------------

TEMPORAL_COLOR = "#3B6FE0"   # blue, thicker: temporal links (with dates)
STATIC_COLOR = "#E8833A"     # orange: static links (no dates)
STATIC_TEXT_COLOR = "#B4561A"  # darker orange, so static link names stay readable
BORDER_COLOR = "#8f8a7e"
NEW_FILL = "#fff3c4"         # pale yellow: new in this step
NEW_BORDER = "#e0a800"
TEXT_COLOR = "#1f1f1f"
QUIET_TEXT = "#4a4a4a"
RED = "#d93025"
PALE_RED = "#fdecea"
FONT = "-apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"

BOX_WIDTH, BOX_HEIGHT = 180, 64

# Where each kind of node sits (top-left corner), and a few words about it.
# The positions never move, so you can watch the same picture grow step by step.
SCHEMA_BOXES = {
    "AccountSummary": (400, 60, "loaded into every chat"),
    "Feature": (760, 60, "what customers ask for"),
    "Company": (400, 200, "a customer account"),
    "Ticket": (760, 200, "a support ticket"),
    "Person": (60, 360, "their people and our reps"),
    "Deal": (400, 360, "one sales opportunity"),
    "Competitor": (760, 360, "a rival in the same deal"),
    "Activity": (60, 540, "a call, email or note"),
    "Play": (760, 540, "a move we made on a deal"),
    "Decision": (400, 660, "why the agent chose"),
    "Term": (1020, 60, "a word teams share"),
    "Definition": (1020, 200, "one team's meaning"),
}

# How each link is drawn: the points the line passes through, and where its name goes.
SCHEMA_LINKS = {
    ("AccountSummary", "SUMMARY_OF", "Company"): ([(490, 124), (490, 198)], (498, 166, "start")),
    ("Deal", "FOR", "Company"): ([(490, 360), (490, 266)], (498, 318, "start")),
    ("Ticket", "RAISED_BY", "Company"): ([(760, 232), (582, 232)], (670, 224, "middle")),
    ("Ticket", "ASKS_FOR", "Feature"): ([(850, 200), (850, 126)], (858, 168, "start")),
    ("Activity", "ASKS_FOR", "Feature"): ([(60, 560), (40, 560), (40, 40), (850, 40), (850, 58)], (620, 34, "middle")),
    ("Company", "PART_OF", "Company"): ([(420, 200), (420, 176), (450, 176), (450, 198)], (412, 180, "end")),
    ("Person", "WORKS_AT", "Company"): ([(150, 360), (150, 232), (398, 232)], (160, 224, "start")),
    ("Person", "POC_FOR", "Deal"): ([(240, 380), (398, 380)], (250, 372, "start")),
    ("Person", "OWNS", "Deal"): ([(240, 410), (398, 410)], (250, 428, "start")),
    ("Deal", "COMPARING_WITH", "Competitor"): ([(580, 392), (758, 392)], (669, 384, "middle")),
    ("Activity", "INVOLVES", "Person"): ([(150, 540), (150, 426)], (158, 488, "start")),
    ("Activity", "ABOUT", "Deal"): ([(240, 556), (440, 556), (440, 426)], (330, 548, "middle")),
    ("Play", "ON", "Deal"): ([(800, 540), (800, 470), (560, 470), (560, 426)], (680, 462, "middle")),
    ("Play", "FROM", "Activity"): ([(760, 592), (242, 592)], (650, 610, "middle")),
    ("Decision", "ABOUT", "Deal"): ([(520, 660), (520, 426)], (528, 640, "start")),
    ("Decision", "BASED_ON", "Activity"): ([(400, 692), (150, 692), (150, 606)], (275, 710, "middle")),
    ("Decision", "BASED_ON", "Ticket"): ([(580, 692), (960, 692), (960, 232), (942, 232)], (952, 470, "end")),
    ("Decision", "CHOSE", "Person"): ([(400, 676), (20, 676), (20, 392), (58, 392)], (70, 668, "start")),
    ("Definition", "DEFINES", "Term"): ([(1110, 200), (1110, 126)], (1118, 168, "start")),
}


def _escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _arrow_markers():
    markers = ""
    for name, color in [("temporal", TEMPORAL_COLOR), ("static", STATIC_COLOR), ("red", RED)]:
        markers += (f'<marker id="arrow-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
                    f'markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{color}"/></marker>')
    return f"<defs>{markers}</defs>"


def _svg(width, height, title, body, left=0, top=0):
    """Wrap the drawing in an SVG picture that shows the area from (left, top)."""
    from IPython.display import SVG
    heading = ""
    if title:
        heading = (f'<text x="{left + 24}" y="{top + 26}" font-size="15" font-weight="600" '
                   f'fill="{TEXT_COLOR}">{_escape(title)}</text>')
    return SVG(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
               f'viewBox="{left} {top} {width} {height}" font-family="{FONT}" font-size="14" '
               f'style="background:#fff">{_arrow_markers()}{heading}{body}</svg>')


def draw_schema(new=()):
    """Draw the kinds of nodes and links in the graph right now. This step's new kinds are yellow."""
    node_labels = set(read_table("MATCH (n) RETURN DISTINCT labels(n)[0] AS node_label")["node_label"])
    link_types = read_table("""MATCH (a)-[r]->(b)
                      RETURN DISTINCT labels(a)[0] AS from_label, type(r) AS link_type, labels(b)[0] AS to_label,
                                      max(CASE WHEN r.valid_from IS NULL THEN 0 ELSE 1 END) AS temporal""")
    body = ""
    xs, ys = [], []          # every point we draw, so the picture can be cropped to fit

    # Links first, so the boxes sit on top of them
    for row in link_types.itertuples():
        key = (row.from_label, row.link_type, row.to_label)
        if key not in SCHEMA_LINKS:
            continue
        points, (label_x, label_y, anchor) = SCHEMA_LINKS[key]
        kind = "temporal" if row.temporal else "static"
        color = TEMPORAL_COLOR if row.temporal else STATIC_COLOR
        width = 2 if row.temporal else 1.5
        path = "M" + " L".join(f"{x} {y}" for x, y in points)
        body += (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
                 f'marker-end="url(#arrow-{kind})"/>')
        weight = "600" if row.temporal else "400"
        text_color = TEXT_COLOR if row.temporal else STATIC_TEXT_COLOR
        body += (f'<text x="{label_x}" y="{label_y}" text-anchor="{anchor}" font-size="15" '
                 f'font-weight="{weight}" fill="{text_color}" stroke="#fff" stroke-width="4" '
                 f'paint-order="stroke">{_escape(row.link_type)}</text>')
        xs += [x for x, y in points]
        ys += [y for x, y in points] + [label_y - 12]

    # One box per kind of node
    for node_label in node_labels:
        if node_label not in SCHEMA_BOXES:
            continue
        x, y, about = SCHEMA_BOXES[node_label]
        if node_label in new:
            fill, border, border_width = NEW_FILL, NEW_BORDER, 2
        else:
            fill, border, border_width = "#fff", BORDER_COLOR, 1.25
        body += (f'<rect x="{x}" y="{y}" width="{BOX_WIDTH}" height="{BOX_HEIGHT}" rx="8" fill="{fill}" '
                 f'stroke="{border}" stroke-width="{border_width}"/>'
                 f'<text x="{x + BOX_WIDTH / 2}" y="{y + 27}" text-anchor="middle" font-size="16.5" font-weight="700" '
                 f'fill="{TEXT_COLOR}">{_escape(node_label)}</text>'
                 f'<text x="{x + BOX_WIDTH / 2}" y="{y + 47}" text-anchor="middle" font-size="13.5" '
                 f'fill="{QUIET_TEXT}">{_escape(about)}</text>')
        xs += [x, x + BOX_WIDTH]
        ys += [y, y + BOX_HEIGHT]

    # Crop to what was drawn, with room for the legend below
    left, right = min(xs) - 24, max(xs) + 24
    top, bottom = min(ys) - 20, max(ys)
    legend_y = bottom + 36
    body += (f'<line x1="{left + 24}" x2="{left + 48}" y1="{legend_y}" y2="{legend_y}" stroke="{TEMPORAL_COLOR}" '
             f'stroke-width="2"/><text x="{left + 56}" y="{legend_y + 4}" font-size="14.5" '
             f'fill="{TEXT_COLOR}">Temporal: has dates</text>'
             f'<line x1="{left + 232}" x2="{left + 256}" y1="{legend_y}" y2="{legend_y}" stroke="{STATIC_COLOR}" '
             f'stroke-width="1.5"/><text x="{left + 264}" y="{legend_y + 4}" font-size="14.5" '
             f'fill="{TEXT_COLOR}">Static: no dates</text>')
    if new:
        body += (f'<rect x="{left + 420}" y="{legend_y - 8}" width="24" height="16" rx="4" fill="{NEW_FILL}" '
                 f'stroke="{NEW_BORDER}"/><text x="{left + 452}" y="{legend_y + 4}" font-size="14.5" '
                 f'fill="{TEXT_COLOR}">New in this step</text>')
    width = max(right - left, 520)
    return _svg(int(width), int(legend_y + 20 - top), "", body, left=int(left), top=int(top))


def _wrap(text, width):
    """Split text into lines of about `width` characters."""
    lines, line = [], ""
    for word in str(text).split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        lines.append(line)
    return lines


def draw_trace(bad_note):
    """Draw every decision and what it relied on. The bad note, and what it touched, are red."""
    rows = read_table("""
        MATCH (x:Decision)-[r:CHOSE|BASED_ON]->(n)
        RETURN x.id AS decision_id, x.question AS question, x.answer AS answer,
               x.needs_review AS needs_review, type(r) AS link,
               n.id AS target_id, coalesce(n.name, n.title, n.kind + ', ' + n.date) AS target
    """)
    decisions = list(dict.fromkeys(rows["decision_id"]))
    targets = list(dict.fromkeys(rows["target_id"]))

    # Decisions on the left, what they relied on to the right
    decision_x, decision_width, decision_height = 24, 300, 96
    target_x, target_width, target_height, target_gap = 560, 220, 36, 12
    targets_height = len(targets) * (target_height + target_gap)
    decision_gap = max(16, (targets_height - len(decisions) * decision_height) / max(len(decisions), 1))
    top = 20

    def decision_y(decision_id):
        return top + decisions.index(decision_id) * (decision_height + decision_gap)

    def target_y(target_id):
        return top + targets.index(target_id) * (target_height + target_gap)

    body = ""
    for row in rows.itertuples():
        start_y = decision_y(row.decision_id) + decision_height / 2
        end_y = target_y(row.target_id) + target_height / 2
        bad = row.target_id == bad_note
        color, kind = (RED, "red") if bad else (STATIC_COLOR, "static")
        body += (f'<path d="M{decision_x + decision_width} {start_y} L{target_x - 2} {end_y}" fill="none" '
                 f'stroke="{color}" stroke-width="{2 if bad else 1.5}" marker-end="url(#arrow-{kind})"/>')
    for decision_id in decisions:
        row = rows[rows["decision_id"] == decision_id].iloc[0]
        y = decision_y(decision_id)
        needs_review = row.needs_review == True
        border = RED if needs_review else TEMPORAL_COLOR
        body += (f'<rect x="{decision_x}" y="{y}" width="{decision_width}" height="{decision_height}" rx="8" '
                 f'fill="#eef4fc" stroke="{border}" stroke-width="2"/>')
        lines = _wrap(row.question, 42)[:2] + ["→ " + str(row.answer)]
        for number, line in enumerate(lines):
            weight = "600" if number < len(lines) - 1 else "400"
            body += (f'<text x="{decision_x + 14}" y="{y + 24 + number * 19}" font-size="13.5" '
                     f'font-weight="{weight}" fill="{TEXT_COLOR}">{_escape(line)}</text>')
        if needs_review:
            body += (f'<text x="{decision_x + 14}" y="{y + 86}" font-size="13" font-weight="600" '
                     f'fill="{RED}">Needs review</text>')
    for target_id in targets:
        row = rows[rows["target_id"] == target_id].iloc[0]
        y = target_y(target_id)
        bad = target_id == bad_note
        fill, border = (PALE_RED, RED) if bad else ("#fff", BORDER_COLOR)
        body += (f'<rect x="{target_x}" y="{y}" width="{target_width}" height="{target_height}" rx="8" '
                 f'fill="{fill}" stroke="{border}" stroke-width="{2 if bad else 1.25}"/>'
                 f'<text x="{target_x + 14}" y="{y + 23}" font-size="13" fill="{RED if bad else TEXT_COLOR}">'
                 f'{_escape(row.target)}</text>')
    bottom = top + max(targets_height, len(decisions) * (decision_height + decision_gap))
    body += (f'<text x="24" y="{bottom + 20}" font-size="13" fill="{QUIET_TEXT}">Red: the bad note, and every '
             f'decision that relied on it.</text>')
    return _svg(820, int(bottom + 36), "", body)


# ---------------------------------------------------------------------------
# The whole system in one picture
# ---------------------------------------------------------------------------

# Each piece: (left, top, width, height, title, lines). Positions never move, so every
# section shows the same picture with its own piece highlighted.
WRITE_COLOR = "#1f9d6b"       # green arrows: writing into memory
READ_COLOR = "#4a4a4a"        # dark arrows: reading from memory
STEP_BADGE = "#1d2b53"        # navy circles: the step that builds each piece
PANEL_FILL = "#eef3fb"

# Each piece of the memory: where it sits, its title and line, its name in Anthropic's
# "components of agent memory", and the steps that build it.
ARCHITECTURE_PIECES = {
    "summary":  dict(x=275, y=70,  w=370, h=84,  title="Account summary", line="short, loaded into every chat",
                     tag="injected context", steps=[2]),
    "facts":    dict(x=275, y=225, w=370, h=84,  title="Facts graph", line="dated links, shared definitions",
                     tag="notes + representations", steps=[1, 5, 6]),
    "log":      dict(x=275, y=380, w=370, h=84,  title="Activity log", line="every note, word for word",
                     tag="transcripts", steps=[1]),
    "sources":  dict(x=20,  y=380, w=200, h=84,  title="Team activity", line="sales, support, product", steps=[1, 5]),
    "dreaming": dict(x=20,  y=140, w=200, h=150, title="Dreaming", line="every night:", steps=[6],
                     more=["fix contradictions,", "flag duplicate people,", "rebuild summaries"]),
    "agent":    dict(x=830, y=70,  w=200, h=394, title="Agents", line="sales, support, product", steps=[2, 3, 7],
                     centered=True),
    "crm":      dict(x=830, y=550, w=200, h=84,  title="CRM", line="live stage, amount", steps=[2, 4]),
}


def _text(x, y, words, anchor="start", size=14, color=None, bold=False):
    weight = ' font-weight="700"' if bold else ""
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color or QUIET_TEXT}" text-anchor="{anchor}"{weight}>'
            f'{_escape(words)}</text>')


def _step_badges(right, top, steps):
    """Navy circles with step numbers, sitting on the top edge of a box."""
    svg = ""
    for position, step in enumerate(reversed(steps)):
        center_x = right - 20 - position * 30
        svg += (f'<circle cx="{center_x}" cy="{top}" r="13" fill="{STEP_BADGE}"/>'
                + _text(center_x, top + 5, str(step), "middle", 14, "#fff", bold=True))
    return svg


def _flow(path, write=False, dashed=False):
    """One arrow: green when it writes memory, dark when it reads."""
    color = WRITE_COLOR if write else READ_COLOR
    marker = "arrow-write" if write else "arrow-read"
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    return f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.2" marker-end="url(#{marker})"{dash}/>'


def _piece(key, lit):
    """One box. A piece built in this step is yellow."""
    piece = ARCHITECTURE_PIECES[key]
    x, y, w, h = piece["x"], piece["y"], piece["w"], piece["h"]
    fill = NEW_FILL if lit else "#fff"
    border = NEW_BORDER if lit else BORDER_COLOR
    dash = ' stroke-dasharray="7 5"' if key == "dreaming" and not lit else ""
    svg = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{border}" '
           f'stroke-width="{3 if lit else 1.6}"{dash}/>')
    if piece.get("centered"):
        svg += _text(x + w / 2, y + h / 2 - 4, piece["title"], "middle", 20, TEXT_COLOR, bold=True)
        svg += _text(x + w / 2, y + h / 2 + 22, piece["line"], "middle", 15)
    else:
        svg += _text(x + 20, y + 34, piece["title"], size=20, color=TEXT_COLOR, bold=True)
        svg += _text(x + 20, y + 60, piece["line"], size=15)
        for number, line in enumerate(piece.get("more", [])):
            svg += _text(x + 20, y + 84 + number * 24, line, size=15)
    if piece.get("tag"):
        svg += (f'<text x="{x + w - 16}" y="{y + 34}" font-size="13" text-anchor="end" fill="#8a8a8a" '
                f'font-style="italic">{_escape(piece["tag"])}</text>')
    svg += _step_badges(x + w, y, piece["steps"])
    return svg


def draw_architecture(highlight=()):
    """Draw the memory as layers, like Anthropic's picture. The pieces built in this step are yellow.
    Keys: sources, write, log, facts, summary, agent, crm, dreaming."""
    body = ""

    # FalkorDB holds the three layers
    body += (f'<rect x="250" y="20" width="420" height="500" rx="16" fill="{PANEL_FILL}" '
             f'stroke="{TEMPORAL_COLOR}" stroke-width="1.6"/>')
    body += _text(460, 50, "FalkorDB · one memory for every team", "middle", 16, TEXT_COLOR, bold=True)
    for key in ["summary", "facts", "log", "sources", "dreaming", "agent", "crm"]:
        body += _piece(key, key in highlight)
    body += _step_badges(320, 496, [9]) + _text(322, 501, "tested after every note")

    # Inside FalkorDB: write a note's facts, rebuild the summary, each fact points to its note
    if "write" in highlight:
        body += f'<rect x="404" y="324" width="160" height="44" rx="8" fill="{NEW_FILL}" stroke="{NEW_BORDER}" stroke-width="2"/>'
    body += _flow("M400 380V313", write=True) + _text(410, 340, "pull out facts,") + _text(410, 358, "end old, add new")
    body += _flow("M460 225V158", write=True) + _text(470, 197, "rebuild")
    body += _flow("M590 309V376", dashed=True) + _text(600, 350, "source")

    # Notes come in; dreaming reads the log and fixes the layers above
    body += _flow("M220 430H271", write=True)
    body += _flow("M220 180C245 180 250 128 271 120", write=True)
    body += _flow("M220 260C245 260 250 267 271 267", write=True)
    body += _flow("M300 380C300 345 150 335 150 294") + _text(165, 345, "reads")

    # The agents read in order, and save their decisions
    body += _flow("M830 112H649") + _text(740, 102, "1. reads first", "middle")
    body += _flow("M830 245H649") + _text(740, 235, "2. then the facts", "middle")
    body += _flow("M830 290H649", write=True) + _text(735, 312, "saves decisions", "middle") + _step_badges(835, 307, [8])
    body += _flow("M830 422H649") + _text(740, 412, "3. searches notes", "middle")

    # The CRM: live numbers out, won or lost back into memory
    body += _flow("M930 464V546") + _text(940, 512, "live numbers")
    body += _flow("M830 592H640V524", write=True) + _text(735, 584, "won / lost", "middle")

    # Key
    body += f'<path d="M20 645H60" stroke="{WRITE_COLOR}" stroke-width="2.2"/>' + _text(70, 650, "writes memory")
    body += f'<path d="M190 645H230" stroke="{READ_COLOR}" stroke-width="2.2"/>' + _text(240, 650, "reads memory")
    body += (f'<path d="M360 645H400" stroke="{READ_COLOR}" stroke-width="2.2" stroke-dasharray="6 5"/>'
             + _text(410, 650, "fact points to its note"))
    body += _step_badges(620, 645, ["n"]) + _text(622, 650, "built in step n")

    markers = "<defs>"
    for name, color in [("arrow-read", READ_COLOR), ("arrow-write", WRITE_COLOR)]:
        markers += (f'<marker id="{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                    f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{color}"/></marker>')
    markers += "</defs>"

    from IPython.display import SVG
    return SVG(f'<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="670" viewBox="0 0 1050 670" '
               f'font-family="{FONT}" style="background:#fff">{markers}{body}</svg>')
