"""Stage 1 of the paper (Sec. 3.2, path beam search): the kept paths P and their relevance scores pi_p.

A path p starts at a query entity node i of V_Q, follows edges in either direction and never revisits a node
(Definition 2). Its hop length |p| is its number of edges, its text the texts of its edges joined by ". ", and its
score pi_p = f_path(q, p) the cross-encoder's probability that the text is relevant to the query q (cgrag.scorers).
With scoring "element" (the element-level ablation of Sec. 5.2), each edge text is scored alone and pi_p is the mean
of the scores of the path's edges.

The search from each i runs L = `depth` rounds. The frontier starts as the trivial path (i). Round l extends every
path of the frontier by every edge at its end to a node off the path, scores the extensions, and keeps the W = `width`
best as the next frontier. The paths of every round are kept, since the answer may lie at any hop distance (eq. kept);
the budget filter of eq. kept is applied in cgrag.beam_model.

Implementation details that the paper leaves out:
  - at a node with more than H = `hub` edges (the edge limit of Sec. 5.1), only H are followed, its relations taken in
    turn by score (hub_order);
  - from round 2 on, at most `branching` extensions of each path are kept;
  - extensions are ranked by pi_p, ties to the lower edge ids, and of the extensions of one path that end at the same
    node only the first is kept;
  - a path that would end at a nameless node outside V_Q is carried on through it in the same round (cgrag.nameless),
    so a round can add more than one edge, and a path of L edges that ends at a nameless node is dropped.

The kept paths of i form a tree (a path's parent is the path it extends). They depend on neither B, gamma nor the
solver, so they are grown once per question and cached (load_or_grow) in data/cache/beam/.
"""
import dataclasses
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .graph import edge_text, node_name
from .nameless import passing

GAMMA = 0.1          # gamma, the per-hop length penalty of eq. rki, by default
VERSION = 1          # of the growth rules, in the cache's key
CHUNK = 4096         # texts scored per call


@dataclass(frozen=True)
class Beam:
    depth: int = 4          # L: rounds of the search, and the most edges of a path
    width: int = 25         # W: paths kept per query entity node and round
    branching: int = 25     # extensions kept per path
    hub: int = 200          # H: edges followed at a node with more
    scoring: str = "path"   # "path": the path text scored; "element": the mean of its edge texts' scores

    def describe(self):
        return dataclasses.asdict(self)

    def key(self):
        element = "-E" if self.scoring == "element" else ""
        return f"D{self.depth}-W{self.width}-B{self.branching}-H{self.hub}-S{element}-v{VERSION}"


@dataclass
class Paths:
    """The kept paths P of a question, parents before children, grouped by query entity node in the order of V_Q."""
    edges: np.ndarray    # (k, max edges) global edge ids, -1 padded
    nodes: np.ndarray    # (k, max edges + 1) global node ids, -1 padded; nodes[c, 0] is the entity
    length: np.ndarray   # (k,)
    parent: np.ndarray   # (k,) path index or -1
    score: np.ndarray    # (k,) pi_p
    scored: int          # texts scored (path texts, and relation texts at hubs)
    seconds: float
    scoring_seconds: float = float("nan")   # of `seconds`, in the scorer's calls (nan in a cache saved without it)

    @property
    def end(self):
        return self.nodes[np.arange(len(self.length)), self.length]

    def path_edges(self, c):
        return [int(e) for e in self.edges[c, :self.length[c]]]

    def path_nodes(self, c):
        return [int(v) for v in self.nodes[c, :self.length[c] + 1]]


class Incidence:
    """The edges at each node of a graph, in either direction, by edge id."""

    def __init__(self, graph):
        m = len(graph.head)
        at = np.concatenate([graph.head, graph.tail])
        other = np.concatenate([graph.tail, graph.head])
        edge = np.concatenate([np.arange(m), np.arange(m)])
        order = np.lexsort((edge, at))
        self.edge, self.other = edge[order], other[order]
        self.start = np.searchsorted(at[order], np.arange(graph.n + 1))

    def at(self, v):
        """(edge ids, other ends) of the edges at node v."""
        s = slice(self.start[v], self.start[v + 1])
        return self.edge[s], self.other[s]


def relation_text(graph, e, v):
    """The text of edge e at its end v without the other end: "<v> r" from v, "r <v>" into v."""
    name = node_name(graph.node_text[v])
    if int(graph.head[e]) == v:
        return edge_text(name, graph.relations[e], "")
    return edge_text("", graph.relations[e], name)


def hub_order(edges, texts, p):
    """The positions of the edges at a node in the order of the hub cut: the relations (texts) ranked by their score
    p, ties to the relation of the lower edge id, are taken in turn, one edge of each, then a second edge of each,
    and so on; within a relation, lower edge ids first."""
    members = {}
    for i in sorted(range(len(edges)), key=lambda i: edges[i]):
        members.setdefault(texts[i], []).append(i)
    ranked = sorted(members, key=lambda t: (-p[t], edges[members[t][0]]))
    return [i for _, _, i in sorted((j, r, i) for r, t in enumerate(ranked) for j, i in enumerate(members[t]))]


class Scorer:
    """The scores of one question's texts, each text scored once (the scorer's scores shift with the batch), and the
    seconds spent in the scorer's calls."""

    def __init__(self, score, question):
        self.score, self.question, self.p, self.scored, self.seconds = score, question, {}, 0, 0.0

    def __call__(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.p]
        for i in range(0, len(missing), CHUNK):
            part = missing[i:i + CHUNK]
            begin = time.perf_counter()
            p = np.asarray(self.score(self.question, part), dtype=float).tolist()
            self.seconds += time.perf_counter() - begin
            self.p.update(zip(part, p))
        self.scored += len(missing)
        return [self.p[t] for t in texts]


def grow(graph, incidence, score, question, terminals, beam):
    """The kept paths of a question (Paths). score(question, texts) -> p in [0, 1] per text."""
    start = time.perf_counter()
    terminals = list(dict.fromkeys(int(t) for t in terminals))
    through = passing(graph, terminals)
    sc = Scorer(score, question)
    own = Scorer(score, question)                   # relation texts at the hubs, scored apart from path texts

    def steps(v):
        es, us = incidence.at(v)
        if len(es) > beam.hub:
            texts = [relation_text(graph, int(e), v) for e in es]
            p = dict(zip(texts, own(texts)))
            keep = sorted(hub_order([int(e) for e in es], texts, p)[:beam.hub])
            es, us = es[keep], us[keep]
        return es, us

    def onward(edges, nodes):
        """The extensions of a path by one step: by one edge, carried on through nameless nodes."""
        out = []
        if len(edges) >= beam.depth:
            return out
        es, us = steps(nodes[-1])
        on = set(nodes)
        for e, u in zip(es, us):
            u = int(u)
            if u in on:
                continue
            ext_edges, ext_nodes = edges + (int(e),), nodes + (u,)
            if not through[u]:
                out.append((ext_edges, ext_nodes))
            elif len(ext_edges) < beam.depth:
                out += onward(ext_edges, ext_nodes)
        return out

    def text(edges):
        return ". ".join(graph.edge_text[e] for e in edges)

    def scores(paths):
        """p of each path (a tuple of edge ids)."""
        if beam.scoring == "path":
            return sc([text(e) for e in paths])
        edges = list(dict.fromkeys(e for es in paths for e in es))
        p = dict(zip(edges, sc([graph.edge_text[e] for e in edges])))
        return [float(np.mean([p[e] for e in es])) for es in paths]

    kept = []   # (parent, edges, nodes, pi_p)
    for s in terminals:                             # one beam search per query entity node i = s
        frontier = [None]                           # the trivial path (s) at round 0
        for _ in range(beam.depth):                 # rounds 1..L
            ext = []                                # (parent, edges, nodes): the one-edge extensions of the frontier
            for parent in frontier:
                edges, nodes = ((), (s,)) if parent is None else kept[parent][1:3]
                ext += [(-1 if parent is None else parent, e, n) for e, n in onward(edges, nodes)]
            if not ext:
                break
            p = scores([e for _, e, _ in ext])      # pi_p of each extension
            ranked = sorted(zip(ext, p), key=lambda c: (-c[1], c[0][1]))
            # the W best extensions become the next frontier, and all of them are kept paths
            frontier, children, ends = [], {}, set()
            for (a, e, n), q in ranked:
                if (a, n[-1]) in ends or children.get(a, 0) >= beam.branching and a >= 0 \
                        or len(frontier) >= beam.width:
                    continue
                ends.add((a, n[-1]))
                children[a] = children.get(a, 0) + 1
                frontier.append(len(kept))
                kept.append((a, e, n, q))

    width = max((len(e) for _, e, _, _ in kept), default=0)
    out_edges = np.full((len(kept), width), -1, dtype=np.int64)
    out_nodes = np.full((len(kept), width + 1), -1, dtype=np.int64)
    for j, (_, e, n, _) in enumerate(kept):
        out_edges[j, :len(e)] = e
        out_nodes[j, :len(n)] = n
    return Paths(edges=out_edges, nodes=out_nodes, length=np.array([len(e) for _, e, _, _ in kept], dtype=np.int64),
                 parent=np.array([a for a, _, _, _ in kept], dtype=np.int64),
                 score=np.array([q for _, _, _, q in kept], dtype=float),
                 scored=sc.scored + own.scored, seconds=time.perf_counter() - start,
                 scoring_seconds=sc.seconds + own.seconds)


def cache_dir(root, scorer_key, beam, graph_key):
    """The growth cache of a scorer (Cross.key: model, precision and instruction), beam settings and graph, shared by
    the datasets on the same graph (cwq-test and cwq-test-edge): a question's growth depends only on its text and V_Q,
    which load_or_grow checks."""
    return Path(root) / "data" / "cache" / "beam" / f"{scorer_key.replace('/', '_')}__{beam.key()}__{graph_key}"


def load_or_grow(cache, graph, incidence, score, q, beam):
    """(Paths, grown now) of question q (id, question, q_nodes): from the cache, or grown and saved when it is
    missing or holds another question text or V_Q."""
    path = Path(cache) / f"{hashlib.sha256(q['id'].encode()).hexdigest()[:16]}.npz"
    terminals = [int(t) for t in dict.fromkeys(q["q_nodes"])]
    if path.exists():
        with np.load(path) as f:
            if str(f["question"]) == q["question"] and f["terminals"].tolist() == terminals:
                return Paths(**{k: f[k] for k in ("edges", "nodes", "length", "parent", "score")},
                             scored=int(f["scored"]), seconds=float(f["seconds"]),
                             scoring_seconds=float(f["scoring_seconds"]) if "scoring_seconds" in f.files
                             else float("nan")), False
    paths = grow(graph, incidence, score, q["question"], terminals, beam)
    save(path, q, terminals, paths)
    return paths, True


def save(path, q, terminals, paths):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, question=np.array(q["question"]), terminals=np.array(terminals, dtype=np.int64),
                        **{k: getattr(paths, k) for k in ("edges", "nodes", "length", "parent", "score", "scored",
                                                           "seconds", "scoring_seconds")})
    tmp.replace(path)
