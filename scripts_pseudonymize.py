"""Make data/private/network_demo.json: same graph, fake person names, personal fields dropped.

Real names never leave data/private/. Names are keyed by their folded form (lowercase, no
accents), the same folding as the 921 count, so people who share a first or full name still do.
"""
import collections
import faulthandler
import json
import os
import random
import sys

sys.path.insert(0, os.path.expanduser("~/github/personal-brain/src"))
from personal_brain.load_graph import fold  # noqa: E402
from faker import Faker  # noqa: E402

faulthandler.dump_traceback_later(60, exit=True)  # never hang silently

d = json.load(open("data/private/network_raw.json"))
rng = random.Random(7)
pool = {"first": set(), "last": set()}
for loc in ["en_US", "en_GB", "de_DE", "fr_FR", "es_ES", "it_IT", "nl_NL", "pt_BR", "sv_SE", "pl_PL"]:
    f = Faker(loc)
    f.seed_instance(7)
    for _ in range(3000):
        for kind, gen in (("first", f.first_name), ("last", f.last_name)):
            v = gen()
            if fold(v).isalpha():
                pool[kind].add(v)
pools = {k: sorted(v) for k, v in pool.items()}
for v in pools.values():
    rng.shuffle(v)
taken = {"first": set(), "last": set()}
maps = {"first": {}, "last": {}}


def fake(kind, real):
    key = fold(real)
    if key not in maps[kind]:
        while pools[kind]:
            v = pools[kind].pop()
            if fold(v) not in taken[kind]:
                break
        else:  # pool used up: join two names, still unique
            while True:
                v = rng.choice(sorted(pool[kind])) + rng.choice(sorted(pool[kind])).lower()
                if fold(v) not in taken[kind]:
                    break
        taken[kind].add(fold(v))
        maps[kind][key] = v
    return maps[kind][key]


KEEP = {"Me": {"id", "name", "title", "location"},
        "Person": {"id", "name", "title", "company", "location", "connected_on"},
        "Company": {"id", "name", "employees", "ipo", "rounds", "last_round", "num_investors",
                    "industries", "well_funded", "funding"},
        "Event": {"id", "name", "date", "venue"}}
nodes, renamed = [], {}
for nid, labels, props in d["nodes"]:
    keep = KEEP.get(labels[0], {"id", "name"})
    p = {k: v for k, v in props.items() if k in keep}
    if labels[0] == "Person" and p.get("name") and fold(p["name"]).split():
        parts = fold(p["name"]).split()  # same tokens the stats count
        new = " ".join([fake("first", parts[0])] + [fake("last", x) for x in parts[1:]])
        renamed[p["name"]] = new
        p["name"] = new
    nodes.append([nid, labels, p])
json.dump({"nodes": nodes, "edges": d["edges"]}, open("data/private/network_demo.json", "w"))


def stats(ns):
    names = [p["name"] for _, l, p in ns if l[0] == "Person" and p.get("name") and fold(p["name"]).split()]
    first = collections.Counter(fold(n).split()[0] for n in names)
    full = collections.Counter(fold(n) for n in names)
    return (len(names), sum(c for c in first.values() if c > 1), sum(1 for c in first.values() if c > 1),
            max(first.values()), sum(1 for c in full.values() if c > 1), sum(c for c in full.values() if c > 1))


print("(people, share_first, shared_first_names, largest_group, shared_full, people_shared_full)")
print("real:", stats(d["nodes"]))
print("demo:", stats(nodes))
dk = {renamed[r] for r in renamed if fold(r) == "david kim"}
print("David Kim ->", dk or "not found")
