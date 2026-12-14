"""A graph of c-graph-rag-data as the attributed knowledge graph G = (V, E) of Definition 1, with the text of every
node and edge.

  node  one per row of nodes.csv. Its text is the text of the row (CWQ: the entity name; PRIME: the node document);
        an unnamed CWQ node (Freebase id) has the empty text.
  edge  one per ordered pair (head, tail) of triples.csv, holding every relation stated from head to tail. Its text
        is "<name of head> <relations> <name of tail>", with the relations in readable form (the last part of a
        Freebase name, underscores as spaces) joined by "; ". An unnamed endpoint adds no name to the text.

A node's name is its text (CWQ) or the "- name: " line of its document (PRIME). Line breaks are read as "\n".
Tokens are counted with o200k_base.
"""
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tiktoken

csv.field_size_limit(2**31 - 1)

# Bump when the node or edge texts change, so that the growth cached for the old texts is not reused.
TEXT_VERSION = 1

_ENC = tiktoken.get_encoding("o200k_base")


def count_tokens(text):
    return len(_ENC.encode(text, disallowed_special=()))


def node_name(text):
    first = text.split("\n", 1)[0]
    return first[len("- name: "):] if first.startswith("- name: ") else text


def readable(relation):
    """people.person.place_of_birth -> place of birth."""
    return relation.rsplit(".", 1)[-1].replace("_", " ")


def edge_text(head_name, relations, tail_name):
    labels = list(dict.fromkeys(readable(r) for r in relations))
    return " ".join(part for part in (head_name, "; ".join(labels), tail_name) if part)


@dataclass
class Graph:
    """Nodes 0..n-1 as in nodes.csv; edges 0..m-1, one per ordered pair, sorted by (head, tail)."""
    node_text: list[str]
    unnamed: np.ndarray
    head: np.ndarray
    tail: np.ndarray
    relations: list[list[str]]   # per edge, the relations of its triples, in file order
    edge_text: list[str]         # an unnamed endpoint adds no name

    @property
    def n(self):
        return len(self.node_text)

    @property
    def m(self):
        return len(self.edge_text)

    def triples(self, e):
        return [[int(self.head[e]), r, int(self.tail[e])] for r in self.relations[e]]


def load_graph(graph_dir):
    graph_dir = Path(graph_dir)
    texts, unnamed = [], []
    with open(graph_dir / "nodes.csv", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if int(row["node"]) != i:
                raise ValueError(f"{graph_dir}/nodes.csv: node ids are not 0..n-1 in order")
            is_unnamed = row.get("unnamed") == "True"
            texts.append("" if is_unnamed else row["text"].replace("\r\n", "\n").replace("\r", "\n"))
            unnamed.append(is_unnamed)
    names = [node_name(t) for t in texts]

    pairs = {}
    with open(graph_dir / "triples.csv", newline="") as f:
        for row in csv.DictReader(f):
            h, r, t = int(row["head"]), row["relation"], int(row["tail"])
            if h == t:
                continue
            rels = pairs.setdefault((h, t), [])
            if r not in rels:
                rels.append(r)
    keys = sorted(pairs)
    head = np.array([h for h, _ in keys], dtype=np.int64)
    tail = np.array([t for _, t in keys], dtype=np.int64)
    relations = [pairs[k] for k in keys]
    etexts = [edge_text(names[h], rels, names[t]) for (h, t), rels in zip(keys, relations)]
    return Graph(node_text=texts, unnamed=np.array(unnamed, dtype=bool), head=head, tail=tail, relations=relations,
                 edge_text=etexts)


def load_questions(data_dir, dataset):
    with open(Path(data_dir) / dataset / "questions.jsonl") as f:
        return [json.loads(line) for line in f]


def graph_key(graph_dir):
    """Hash of the graph files and the text version."""
    h = hashlib.sha256(json.dumps([TEXT_VERSION]).encode())
    for name in ("nodes.csv", "triples.csv"):
        with open(Path(graph_dir) / name, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
    return h.hexdigest()[:16]
