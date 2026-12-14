"""Whether an LLM reads the relations a question asks for, choosing them among the relations near its entities,
measured against the relations of its gold SPARQL query (the perfect reading). Its rows give the named relations
of the datasets of Sec. 4.2 (cwq-eval-edge, cwq-test-edge), which src/cwq_edge_build.py of c-graph-rag-data reads.

    uv run python -m cgrag.experiments.relation_llm_check [--dataset cwq-eval] [--models M ...] [--radius 2]
        [--limit N] [--workers 8] [--tag T] [--seed ROWS ...] [--data DIR]

Questions: those of the dataset whose evidence (evidence.jsonl) is complete and reaches every gold answer.
Gold: the evidence triples, without those of common.topic.notable_types (a type, not a relation); G the distinct
relations of the remaining triples.
Candidates: the relations of the edges with an end at most radius - 1 edges from an entity of V_Q, edges taken in
either direction (radius 2, the default: the relations of paths of two edges from an entity), without
common.topic.notable_types.
Correct: a returned relation is correct when it is on the gold paths, that is, an edge of the graph that carries it
joins, in either direction, the two nodes of a gold triple; so the reverse name of a gold relation, and the other
names of the same link, count. A gold triple is found when a returned relation is on its two nodes.
Each model gets the question, the names of its entities (V_Q) and the candidates by their full Freebase names, and
returns the relations the question asks about, as many as it judges; a returned name that is not a candidate counts
as wrong. A reply without a JSON array of names is asked again, ATTEMPTS times in all; seconds and tokens are those of all
attempts. Models: groq:<id> through the Groq API (GROQ_API_KEY), openrouter:<id> through OpenRouter
(OPENROUTER_API_KEY); temperature 0.

Report per model; returned is a mean over the questions it answered, every other score a mean over all questions,
a failed question scoring 0:
  returned     mean relations returned (|G| the mean of the perfect reading)
  precision    per question, the share of the returned relations that are correct
  all correct  the share of questions whose returned relations are all correct (and not empty)
  recall       per question, the share of gold triples found
  all found    the share of questions whose gold triples are all found
  exact        all correct and all found
  failed       questions without a usable reply
plus the seconds per question and the prompt and completion tokens per question.
Output in data/output/<dataset>/relation-llm-check/ (relation-llm-check-<tag>/ with --tag): rows.jsonl (one row per
question and model) and report.md.

Cache: every usable reply is appended, as it arrives, to data/output/<dataset>/relation-llm-cache.jsonl, keyed by the
model, the system prompt, the question's prompt and the call settings; a call whose key is there is not made, and its
row takes the reply, seconds and tokens of the cached one (cached: true). A reply without a JSON array is not cached.
--seed adds the usable replies of earlier rows.jsonl files to the cache, keyed with the current system prompt and
settings: only for rows made with them.
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
from dotenv import load_dotenv
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..graph import load_graph, load_questions

ROOT = Path(__file__).resolve().parents[2]
TYPE_RELATION = "common.topic.notable_types"
ATTEMPTS = 3  # a reply without a JSON array (e.g. reasoning caught in a loop until the token limit) is asked again
MODELS = ["groq:openai/gpt-oss-20b", "openrouter:anthropic/claude-sonnet-5.5", "openrouter:openai/gpt-6-luna"]
SYSTEM = ("You link questions to a knowledge graph (Freebase). Given a question, the entities it names, and a list "
          "of relations found near those entities in the graph, return the relations that the question asks about: "
          "those of the edges on the paths from the named entities to the answer. A path may pass through entities "
          "the question does not name: return one relation for each edge of each path, the edges that lead from a "
          "named entity to such an intermediate entity as well as the edges that lead to the answer. Copy each name "
          "exactly from the list. Reply with a JSON array of names and nothing else.")


SETTINGS = {"temperature": 0, "max_tokens": 8192}



def gold_questions(data, dataset, limit):
    """The questions whose evidence is complete and reaches every gold answer, each with its gold triples."""
    questions = {q["id"]: q for q in load_questions(data, dataset)}
    out = []
    with open(Path(data) / dataset / "evidence.jsonl") as f:
        for e in map(json.loads, f):
            q = questions.get(e["id"])
            if q is None or e["status"] != "complete" or not set(q["a_nodes"]) <= set(e["answers_reached"]):
                continue
            triples = [(h, r, t) for h, r, t in e["triples"] if r != TYPE_RELATION]
            if triples:
                out.append((q, triples))
    return out[:limit] if limit else out


class Relations:
    """The relations of the graph, those of each node pair joined either way, and the edges as (end, end, id)."""

    def __init__(self, g):
        self.names = sorted({r for rs in g.relations for r in rs if r != TYPE_RELATION})
        index = {r: i for i, r in enumerate(self.names)}
        self.of_pair = {}
        ends, rel = [], []
        for h, t, rs in zip(g.head.tolist(), g.tail.tolist(), g.relations):
            for r in rs:
                if r == TYPE_RELATION:
                    continue
                self.of_pair.setdefault((min(h, t), max(h, t)), set()).add(index[r])
                ends.append((h, t))
                rel.append(index[r])
        ends = np.array(ends, dtype=np.int64)
        self.head, self.tail, self.rel = ends[:, 0], ends[:, 1], np.array(rel, dtype=np.int64)
        n = g.n
        self.adj = csr_matrix((np.ones(2 * len(g.head), dtype=np.int8),
                               (np.concatenate([g.head, g.tail]), np.concatenate([g.tail, g.head]))), shape=(n, n))

    def candidates(self, q_nodes, radius):
        """The relation ids of the edges with an end at most radius - 1 edges from a node of q_nodes."""
        d = np.atleast_2d(dijkstra(self.adj, indices=q_nodes, unweighted=True, limit=radius - 1 + 0.5)).min(0)
        near = np.isfinite(d)
        return np.unique(self.rel[near[self.head] | near[self.tail]])

    def on_pair(self, h, t):
        return self.of_pair.get((min(h, t), max(h, t)), set())


def pct(x):
    return f"{100 * x:.1f}"


def prompt(question, entities, relations):
    return (f"Question: {question}\nEntities: {'; '.join(entities)}\nRelations:\n" + "\n".join(relations))


class Client:
    """One chat model behind an OpenAI-compatible endpoint."""

    URLS = {"groq": "https://api.groq.com/openai/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions"}
    KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}

    def __init__(self, spec):
        self.provider, self.model = spec.split(":", 1)
        self.http = httpx.Client(timeout=300, headers={"Authorization": f"Bearer {os.environ[self.KEYS[self.provider]]}"})

    def ask(self, user, retries=8):
        body = {"model": self.model, **SETTINGS,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
        for attempt in range(retries):
            try:
                r = self.http.post(self.URLS[self.provider], json=body)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(str(r.status_code), request=r.request, response=r)
                r.raise_for_status()
                d = r.json()
                text = d["choices"][0]["message"].get("content") or ""
                return text, d.get("usage", {})
            except (httpx.HTTPError, KeyError, ValueError):
                if attempt == retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt))


class Cache:
    """The usable replies, one JSON line each, keyed by key(); appended as they arrive."""

    def __init__(self, path):
        self.path, self.lock, self.entries = path, threading.Lock(), {}
        if path.exists():
            with open(path) as f:
                for e in map(json.loads, f):
                    self.entries[e["key"]] = e

    @staticmethod
    def key(spec, user):
        return hashlib.sha256(json.dumps([spec, SYSTEM, user, SETTINGS]).encode()).hexdigest()

    def get(self, spec, user):
        return self.entries.get(self.key(spec, user))

    def put(self, spec, user, qid, text, seconds, spent):
        e = {"key": self.key(spec, user), "model": spec, "id": qid, "reply": text, "seconds": seconds, **spent}
        with self.lock:
            if e["key"] in self.entries:
                return
            self.entries[e["key"]] = e
            with open(self.path, "a") as f:
                f.write(json.dumps(e) + "\n")


def parse(text):
    """The names of the first JSON array of strings in the reply, or None."""
    for m in re.finditer(r"\[.*?\]", text, re.S):
        try:
            v = json.loads(m.group(0))
        except ValueError:
            continue
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            return v
    return None


def main():
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="cwq-eval")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--radius", type=int, default=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tag", help="output in relation-llm-check-<tag>")
    p.add_argument("--seed", type=Path, nargs="*", default=[], help="rows.jsonl files whose replies go to the cache")
    p.add_argument("--data", type=Path, default=os.environ.get("CGRAG_DATA"))
    args = p.parse_args()
    if args.data is None:
        p.error("no data directory: pass --data or set CGRAG_DATA")

    questions = gold_questions(args.data, args.dataset, args.limit)
    g = load_graph(args.data / args.dataset)
    rels = Relations(g)
    index = {r: i for i, r in enumerate(rels.names)}
    work = []
    for q, triples in questions:
        c = rels.candidates(q["q_nodes"], args.radius)
        pairs_found = [rels.on_pair(h, t) for h, _, t in triples]
        work.append((q, triples, c, pairs_found, prompt(q["question"], [g.node_text[v] for v in q["q_nodes"]],
                                                        [rels.names[i] for i in c.tolist()])))

    out = ROOT / "data" / "output" / args.dataset / ("relation-llm-check" + (f"-{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    cache = Cache(ROOT / "data" / "output" / args.dataset / "relation-llm-cache.jsonl")
    user_of = {q["id"]: user for q, *_, user in work}
    for path in args.seed:
        with open(path) as f:
            for r in map(json.loads, f):
                if r["returned"] is not None and r["id"] in user_of:
                    cache.put(r["model"], user_of[r["id"]], r["id"], r["reply"], r["seconds"],
                              {"prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"]})
    rows, timing = [], {}
    for spec in args.models:
        client = Client(spec)

        def one(item):
            q, triples, c, pairs_found, user = item
            hit = cache.get(spec, user)
            if hit is not None:
                return score(q, triples, c, pairs_found, spec, hit["reply"], hit["seconds"],
                             {"prompt_tokens": hit["prompt_tokens"], "completion_tokens": hit["completion_tokens"]},
                             cached=True)
            t0, spent = time.time(), {"prompt_tokens": 0, "completion_tokens": 0}
            for _ in range(ATTEMPTS):
                try:
                    text, usage = client.ask(user)
                except Exception as e:  # noqa: BLE001 - a question whose calls all failed is reported as failed
                    text, usage = f"ERROR {e!r}", {}
                for key in spent:
                    spent[key] += usage.get(key) or 0
                if parse(text) is not None:
                    cache.put(spec, user, q["id"], text, time.time() - t0, spent)
                    break
            return score(q, triples, c, pairs_found, spec, text, time.time() - t0, spent, cached=False)

        def score(q, triples, c, pairs_found, spec, text, seconds, spent, cached):
            names = parse(text)
            row = {"id": q["id"], "question": q["question"], "model": spec, "reply": text, "returned": names,
                   "gold": sorted({r for _, r, _ in triples}), "seconds": seconds, "cached": cached, **spent}
            if names is not None:
                in_c = set(c.tolist())
                ids = [index[n] if n in index and index[n] in in_c else None for n in dict.fromkeys(names)]
                correct = set().union(*pairs_found)
                ok = [i is not None and i in correct for i in ids]
                found = [bool(rs & {i for i in ids if i is not None}) for rs in pairs_found]
                row.update(n_returned=len(ids), precision=float(np.mean(ok)) if ok else 0.0,
                           all_correct=bool(ok) and all(ok), recall=float(np.mean(found)), all_found=all(found))
            return row

        t0 = time.time()
        with ThreadPoolExecutor(args.workers) as ex:
            got = list(ex.map(one, work))
        timing[spec] = time.time() - t0
        rows += got
        with open(out / "rows.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(spec, f"{timing[spec]:.0f} s", flush=True)

    n_gold = np.mean([len({r for _, r, _ in t}) for _, t, *_ in work])
    lines = [f"# Relation detection by an LLM, {args.dataset}", "",
             f"{len(questions)} questions (evidence complete and reaching every gold answer); candidates: the "
             f"relations within radius {args.radius} of the entities; perfect reading: |G| = {n_gold:.2f} relations "
             "per question, 100 on all scores.", "",
             "| model | returned | precision | all correct | recall | all found | exact | failed | s per question | "
             "prompt tokens | completion tokens |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for spec in args.models:
        rs = [r for r in rows if r["model"] == spec]
        ok = [r for r in rs if r["returned"] is not None]
        # a failed question counts as wrong in every score
        def share(key):
            return pct(sum(r[key] for r in ok) / len(rs))
        lines.append(f"| {spec} | {np.mean([r['n_returned'] for r in ok]):.2f} | {share('precision')} | "
                     f"{share('all_correct')} | {share('recall')} | {share('all_found')} | "
                     f"{pct(sum(r['all_correct'] and r['all_found'] for r in ok) / len(rs))} | {len(rs) - len(ok)} | "
                     f"{np.mean([r['seconds'] for r in rs]):.1f} | "
                     f"{np.mean([r['prompt_tokens'] for r in rs]):.0f} | "
                     f"{np.mean([r['completion_tokens'] for r in rs]):.0f} |")
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
