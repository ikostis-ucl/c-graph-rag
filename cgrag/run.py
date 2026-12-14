"""Retrieve, select and answer every question of a dataset, and write one run file per solver, budget and gamma.

    uv run python -m cgrag.run --dataset cwq-eval [--budget 125 250 500] [--solver greedy cp-sat]
        [--gamma 0.1 ...] [--scoring path] [--answer-type] [--relations] [--no-generate] [--data DIR]

Several solvers, budgets and gammas run every combination in turn, the scorer and graph loaded once.

For each question (Fig. 2 of the paper):
  1. Stage 1 (Sec. 3.2, cgrag.beam_search): the kept paths, grown by beam search from each query entity node of V_Q
     (q_nodes of questions.jsonl), cached in data/cache/beam/ and shared by the datasets on the same graph;
  2. Stage 2 (Sec. 3.3, cgrag.beam_model): the selection within the budget B, by --solver greedy or cp-sat;
  3. the selection, written as one tree per query entity node (Sec. 3.1, cgrag.context), is the context of the
     generator (cgrag.generate), which answers with "ans:" lines.
retrieval_time_s covers steps 1 and 2 and the writing of the context; growth_time_s is the (cached) growth's seconds,
which retrieval_time_s includes, scoring_time_s the part of them in the scorer's calls (null for a growth cached
without it), solve_time_s the seconds of step 2's selection and greedy_time_s the part of them until the greedy
selection is made (all of them for greedy), instance_time_s the seconds of building the instance of step 2 (the best
path of each entity to each node, the values, the candidate answers) before the selection.

With --answer-type (Sec. 4.1), V_t holds the nodes of the type the question asks for (its answer_type; a list of
types asks for the nodes of all of them), read from node_types.csv of the dataset (cwq-eval-node, cwq-test-node). The
run file stems get "-typed", and each question records type_candidates (candidate answers of the type) and type_met
(the selection holds one, false for an empty selection; null when the question asks for no type).

With --relations (Sec. 4.2), E_k holds the edges of the pairs of nodes that a triple of the k-th relation the question
names (its `relations`, Freebase relation names) joins, in either direction, since Freebase states a fact once from
each end, under a relation and its inverse; for the datasets with named relations (cwq-eval-edge, cwq-test-edge). The
run file stems get "-rel", and each question records relation_candidates (candidate answers with paths through every
named relation) and relations_met (the selection holds one, false for an empty selection; null when the question names
no relation).

Run files go to data/output/<dataset>/B<budget>__<solver>-beam-search[-element][-typed][-rel][-g<gamma>]__cross__<tag>.json
(-element with --scoring element, -g unless gamma is 0.1), where the tag is a hash of the whole setting (the generator's name included, not its prompt),
of the questions and of the code of the retrieval (RETRIEVAL_CODE), so runs that differ in any of them never
overwrite each other or share answers. Answers are saved as they come in data/output/<dataset>/.partial/, so an
interrupted run resumes. A question the generator fails to answer is kept with its retrieval and a
generation_error; the run file is then not written, and the same command answers it again without retrieving; so
does an answer saved under another prompt or temperature (answer_key). --no-generate writes the retrieval only, with
empty predictions and "none" as the generator.

Answers are also cached across runs in data/cache/answers/, by the generator's name, temperature, prompt and message
(context and question): a context already answered, in any run (greedy and cp-sat, two budgets or two datasets that
select the same lines), gets the same answer without a call, as a decoding at temperature 0 would. answer_reused marks
such an answer.
"""
import argparse
import csv
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from . import beam_model as bm
from . import beam_search as bs
from .generate import DEFAULT_MODEL, SYSTEM, USER, Generator
from .graph import count_tokens, graph_key, load_graph, load_questions
from .scorers import MODEL, Cross
from .solver import CpSatSolver

ROOT = Path(__file__).resolve().parent.parent
METHOD = "c-graph-rag"
NAMED_WIDTH, NAMED_HUB = 50, 200   # run names carry -w/-h unless the width and hub are these, the defaults of the
                                   # runs named before the default width moved to 25, so names stay unambiguous
SOLVERS = ["greedy", "cp-sat"]
# the modules a retrieval and its context depend on; a change to any of them changes the tag
RETRIEVAL_CODE = ["beam_model.py", "beam_search.py", "context.py", "graph.py", "nameless.py", "run.py", "scorers.py",
                  "solver.py"]


def load_node_types(graph_dir):
    """type -> set of the nodes of that type, from node_types.csv (node, type)."""
    types = {}
    with open(Path(graph_dir) / "node_types.csv", newline="") as f:
        for row in csv.DictReader(f):
            types.setdefault(row["type"], set()).add(int(row["node"]))
    return types


class AnswerCache:
    """Generator replies, one file per message, keyed by the generator's name, temperature, prompt and message."""

    def __init__(self, folder, generator_name, temperature, system):
        self.folder, self.prefix = Path(folder), json.dumps([generator_name, temperature, system, USER])

    def path(self, question, context):
        key = hashlib.sha256((self.prefix + USER.format(context=context, question=question)).encode()).hexdigest()
        return self.folder / key[:2] / f"{key[2:24]}.json"

    def get(self, question, context):
        path = self.path(question, context)
        return json.loads(path.read_text())["prediction"] if path.exists() else None

    def put(self, question, context, prediction):
        path = self.path(question, context)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"prediction": prediction}))
        tmp.replace(path)


class BeamRetriever:
    """Paths grown from V_Q by beam search (cached), then the selection `name` (greedy or cp-sat, its instance
    `solver`) of the answer model (cgrag.beam_model)."""

    def __init__(self, graph, scorer, cache, beam, gamma, name, solver, node_types=None, relations=False):
        self.g, self.cache, self.beam, self.gamma, self.name, self.solver = graph, cache, beam, gamma, name, solver
        self.node_types = node_types   # type -> nodes, with --answer-type
        self.edges_of = None           # relation -> the edges of the pairs it joins, with --relations
        if relations:
            pair = {}                  # the edges of each pair of nodes, either direction
            for e in range(graph.m):
                pair.setdefault(frozenset((int(graph.head[e]), int(graph.tail[e]))), []).append(e)
            self.edges_of = {}
            for es in pair.values():
                for r in {r for e in es for r in graph.relations[e]}:
                    self.edges_of.setdefault(r, set()).update(es)
        self.incidence = bs.Incidence(graph)
        self.score = scorer.score

    def retrieve(self, q, budget):
        paths, _ = bs.load_or_grow(self.cache, self.g, self.incidence, self.score, q, self.beam)   # Stage 1
        begin = time.perf_counter()
        typed = None                                # V_t (Sec. 4.1)
        if self.node_types is not None and q.get("answer_type"):
            asked = q["answer_type"]
            asked = [asked] if isinstance(asked, str) else asked   # several types: the nodes of all of them
            typed = set.intersection(*(self.node_types.get(t, set()) for t in asked))
        named = None                                # E_1, ..., E_m (Sec. 4.2)
        if self.edges_of is not None and q.get("relations"):
            named = [self.edges_of.get(r, set()) for r in q["relations"]]
        bi = bm.beam_instance(self.g, paths, q["q_nodes"], budget, typed, self.gamma, named)
        instance_seconds = time.perf_counter() - begin
        sel = bm.select(self.name, self.solver, bi)   # Stage 2
        steps = [bi.steps[k] for k in np.flatnonzero(sel.steps)]
        edges = sorted({int(e) for _, es in steps for e in es})
        entry = {"id": q["id"], "nodes": sorted(set(bi.terminals) | {int(v) for ns, _ in steps for v in ns}),
                 "edges": [t for e in edges for t in self.g.triples(e)], "context": bm.context_of(self.g, bi, sel)}
        entry.update(status="no_candidates" if len(bi.candidates) == 0 else sel.status, objective=sel.objective,
                     bound=sel.bound, gap=sel.gap, solve_time_s=sel.seconds, greedy_time_s=sel.greedy_seconds, instance_time_s=instance_seconds, growth_time_s=float(paths.seconds),
                     scoring_time_s=None if np.isnan(paths.scoring_seconds) else float(paths.scoring_seconds),
                     texts_scored=int(paths.scored), paths_kept=len(paths.length), paths_in_budget=len(bi.paths),
                     paths_selected=len(sel.paths), candidate_answers=len(bi.candidates),
                     answers_selected=int(sel.paid.sum()), candidate_steps=len(bi.steps),
                     steps_selected=len(steps), selected_length=bi.base + int(bi.step_len[sel.steps].sum()))
        if self.node_types is not None:
            entry.update(type_candidates=None if bi.typed is None else len(bi.typed),
                         type_met=None if bi.typed is None else bool(sel.paid[bi.typed].any()))
        if self.edges_of is not None:
            entry.update(relation_candidates=None if named is None else int(bm.allowed(bi).sum()),
                         relations_met=None if named is None else bool(sel.paid.any()))
        entry["retrieval_time_s"] = float(paths.seconds) + time.perf_counter() - begin
        entry["tokens"] = count_tokens(entry["context"])
        return entry


def main():
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True)
    p.add_argument("--budget", type=int, nargs="+", default=[500])
    p.add_argument("--solver", choices=SOLVERS, nargs="+", default=["cp-sat"])
    p.add_argument("--max-length", type=int, default=bs.Beam.depth,
                   help="steps of the search, and the most edges of a path")
    p.add_argument("--width", type=int, default=bs.Beam.width, help="paths kept per entity and step")
    p.add_argument("--branching", type=int, default=bs.Beam.branching, help="extensions kept per path")
    p.add_argument("--hub", type=int, default=bs.Beam.hub, help="edges followed at a node with more")
    p.add_argument("--scoring", choices=["path", "element"], default=bs.Beam.scoring,
                   help="path: the path text scored; element: each edge text scored alone, p the mean")
    p.add_argument("--gamma", type=float, nargs="+", default=[bs.GAMMA],
                   help="value lost per edge of a path (p - gamma * length)")
    p.add_argument("--answer-type", action="store_true",
                   help="the selection holds a candidate answer of the requested type (node_types.csv)")
    p.add_argument("--relations", action="store_true",
                   help="the selection holds a candidate answer with paths through the relations the question names")
    p.add_argument("--scorer-model", default=MODEL, help="the cross-encoder")
    p.add_argument("--time-limit", type=float, default=5.0, help="cp-sat: seconds of solving per question")
    p.add_argument("--threads", type=int, default=8, help="cp-sat: threads")
    p.add_argument("--no-generate", action="store_true", help="retrieval only; predictions are empty")
    p.add_argument("--generator", default=DEFAULT_MODEL)
    p.add_argument("--workers", type=int, default=4, help="concurrent generator requests")
    p.add_argument("--data", type=Path, default=os.environ.get("CGRAG_DATA"))
    p.add_argument("--output", type=Path, default=Path(os.environ.get("CGRAG_OUTPUT", ROOT / "data" / "output")))
    p.add_argument("--cache-dir", default=None, help="model cache (default: the Hugging Face cache)")
    args = p.parse_args()
    if args.data is None:
        p.error("no data directory: pass --data or set CGRAG_DATA")
    if args.answer_type and not (args.data / args.dataset / "node_types.csv").exists():
        p.error(f"{args.dataset} has no node_types.csv: use a graph with node types (cwq-eval-node, cwq-test-node)")

    if args.relations:
        with open(args.data / args.dataset / "questions.jsonl") as f:
            if not any("relations" in json.loads(line) for line in f):
                p.error(f"{args.dataset} names no relations: use a dataset with named relations (cwq-eval-edge, "
                        "cwq-test-edge)")

    key = graph_key(args.data / args.dataset)
    graph = load_graph(args.data / args.dataset)
    questions = load_questions(args.data, args.dataset)
    questions_key = hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest()[:16]
    code_key = hashlib.sha256(b"".join((Path(__file__).parent / f).read_bytes() for f in RETRIEVAL_CODE)).hexdigest()[:16]
    scorer = Cross(args.scorer_model, args.cache_dir)
    scorer.score("warm-up", ["warm-up"])
    generator = None if args.no_generate else Generator(args.generator)
    generator_name = "none" if args.no_generate else args.generator
    # the prompt and temperature are not in the tag: an answer saved under others is answered again
    system = SYSTEM
    answer_key = None if generator is None else hashlib.sha256(
        json.dumps([generator_name, generator.temperature, system, USER]).encode()).hexdigest()[:12]
    answers = None if generator is None else AnswerCache(ROOT / "data" / "cache" / "answers", generator_name,
                                                         generator.temperature, system)

    beam = bs.Beam(depth=args.max_length, width=args.width, branching=args.branching, hub=args.hub,
                   scoring=args.scoring)
    cache = bs.cache_dir(ROOT, scorer.key(), beam, key)
    node_types = load_node_types(args.data / args.dataset) if args.answer_type else None
    types_key = hashlib.sha256((args.data / args.dataset / "node_types.csv").read_bytes()).hexdigest()[:16] \
        if args.answer_type else None
    combos = [(name, gamma, budget) for gamma in args.gamma for name in args.solver for budget in args.budget]
    for name, gamma, budget in combos:
        solver = CpSatSolver(args.time_limit, args.threads) if name == "cp-sat" else None
        out_dir = args.output / args.dataset
        retriever = BeamRetriever(graph, scorer, cache, beam, gamma, name, solver, node_types, args.relations)
        described = {"solver": name} if solver is None else solver.describe()
        settings = {"candidates": "beam-search", **beam.describe(), "gamma": gamma, "objective": "answer",
                    "temperature": bm.TEMPERATURE}
        if args.answer_type:
            settings["answer_type"] = True
        if args.relations:
            settings["relations"] = True
        config = [METHOD, args.dataset, key, questions_key, code_key, budget, described, settings,
                  generator_name, scorer.describe()] + ([types_key] if args.answer_type else [])
        tag = hashlib.sha256(json.dumps(config).encode()).hexdigest()[:12]
        suffix = ("-element" if args.scoring == "element" else "") + ("-typed" if args.answer_type else "") + ("-rel" if args.relations else "") + (f"-w{beam.width}" if beam.width != NAMED_WIDTH else "") + (f"-h{beam.hub}" if beam.hub != NAMED_HUB else "") + (f"-g{gamma:g}" if gamma != bs.GAMMA else "")
        stem = f"B{budget}__{name}-beam-search{suffix}__cross__{tag}"
        label = f"{args.dataset} B={budget} {name} beam-search{suffix}"
        partial = out_dir / ".partial" / f"{stem}.jsonl"
        partial.parent.mkdir(parents=True, exist_ok=True)
        done = {}
        if partial.exists():
            with open(partial) as f:
                for line in f:
                    entry = json.loads(line)
                    done[entry["id"]] = entry
        lock = threading.Lock()

        def finish(entry, question):
            entry.pop("generation_error", None)
            entry["answer_key"] = answer_key
            entry["answer_reused"] = False
            if generator is None:
                entry["prediction"] = ""
            elif (reused := answers.get(question, entry["context"])) is not None:
                entry["prediction"], entry["answer_reused"] = reused, True
            else:
                try:
                    entry["prediction"] = generator.answer(question, entry["context"], system=system)
                    answers.put(question, entry["context"], entry["prediction"])
                except Exception as err:   # kept with its retrieval; answered again when the run is resumed
                    entry["prediction"], entry["generation_error"] = "", f"{type(err).__name__}: {err}"
                    print(f"      no answer for {entry['id']}: {entry['generation_error']}", flush=True)
            with lock, open(partial, "a") as f:
                f.write(json.dumps(entry) + "\n")
            return entry

        todo = [q for q in questions if q["id"] not in done]
        unanswered = [q for q in questions if q["id"] in done and ("generation_error" in done[q["id"]]
                                                                    or done[q["id"]].get("answer_key") != answer_key)]
        print(f"{label}: {len(questions) - len(todo)} done, {len(todo)} to go"
              + (f", {len(unanswered)} to answer again" if unanswered else ""), flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            futures = [pool.submit(finish, done[q["id"]], q["question"]) for q in unanswered]
            for i, q in enumerate(todo, 1):
                print(f"  {i}/{len(todo)} {q['id']}: {q['question']}", flush=True)
                entry = retriever.retrieve(q, budget)
                n_named = sum(1 for v in entry["nodes"] if graph.node_text[v])
                print(f"      {entry['status']} {entry['retrieval_time_s']:.1f}s {entry['tokens']} tokens, "
                      f"{len(entry['nodes'])} nodes ({n_named} named), "
                      f"{len({(h, t) for h, _, t in entry['edges']})} edges", flush=True)
                futures.append(pool.submit(finish, entry, q["question"]))
            for fut in futures:
                entry = fut.result()
                done[entry["id"]] = entry

        failed = [q["id"] for q in questions if "generation_error" in done[q["id"]]]
        if failed:
            print(f"  !! {len(failed)} question(s) without an answer, no run file written; the same command answers "
                  f"them again: {', '.join(failed)}", flush=True)
            continue
        run = {"method": METHOD, "dataset": args.dataset, "budget": budget, "generator": generator_name,
               **scorer.describe(), **described, **settings,
               "queries": [done[q["id"]] for q in questions]}
        path = out_dir / f"{stem}.json"
        path.write_text(json.dumps(run, indent=1) + "\n")
        print(f"  -> {path}", flush=True)



if __name__ == "__main__":
    main()
