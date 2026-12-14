"""The sweep of the budget B: one run of cgrag.run per budget, from 50 tokens up to the budget at which every kept
path of every question fits, each answered by the generator and written as cgrag.run writes it.

    uv run python -m cgrag.sweeps.budget --dataset cwq-eval --ceiling
    uv run python -m cgrag.sweeps.budget --dataset cwq-eval [--budget 50 75 ...] [--solver cp-sat] [--passes 3]

--ceiling prints, per question, the tokens of the context that holds every kept path (the entity lines plus every
step of every path, as the budget row counts them): the budget above which the instance of the question no longer
changes. Its largest value over the questions is the last budget the sweep needs; past it every run is the same.

The growth does not depend on the budget: every run reads the cached growth. A question the generator fails to
answer, or a run that stops on an error, leaves its run file unwritten; the sweep is then run again, which answers
only what is missing, until every run file is written or after --passes passes.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

from .. import beam_model as bm
from .. import beam_search as bs
from ..graph import graph_key, load_graph, load_questions
from ..scorers import MODEL, Cross
from .gamma import run_once

ROOT = Path(__file__).resolve().parent.parent.parent
BUDGETS = [50, 75, 125, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 15000]   # 15000: every kept path of every cwq-eval question fits (largest 14271)


def ceiling(args):
    """Per question, the tokens of the context that holds every kept path; prints their distribution."""
    data = Path(args.data)
    graph = load_graph(data / args.dataset)
    questions = load_questions(data, args.dataset)
    scorer = Cross(MODEL)
    beam = bs.Beam()
    cache = bs.cache_dir(ROOT, scorer.key(), beam, graph_key(data / args.dataset))
    incidence = bs.Incidence(graph)
    full, grown = [], 0
    for q in questions:
        paths, new = bs.load_or_grow(cache, graph, incidence, scorer.score, q, beam)
        grown += new
        bi = bm.beam_instance(graph, paths, q["q_nodes"], 10 ** 9)
        full.append(bi.base + int(bi.step_len.sum()))
    full = np.array(full)
    print(f"{args.dataset}: {len(full)} questions, {grown} grown now (the others from the cache)")
    print("tokens of every kept path, per question:")
    for p in (10, 25, 50, 75, 90, 95, 99, 100):
        print(f"  p{p:<3} {np.percentile(full, p):8.0f}")
    for b in BUDGETS:
        print(f"  B = {b:<5} holds every kept path of {np.mean(full <= b + 1) * 100:5.1f}% of the questions")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--ceiling", action="store_true", help="print the budget at which every kept path fits")
    p.add_argument("--budget", type=int, nargs="+", default=BUDGETS)
    p.add_argument("--solver", nargs="+", default=["cp-sat"])
    p.add_argument("--passes", type=int, default=3, help="the most runs of the whole sweep")
    p.add_argument("--data", default=os.environ.get("CGRAG_DATA"))
    args = p.parse_args()
    if args.ceiling:
        ceiling(args)
        return
    cmd = [sys.executable, "-m", "cgrag.run", "--dataset", args.dataset, "--budget", *map(str, args.budget),
           "--solver", *args.solver] + (["--data", args.data] if args.data else [])
    for k in range(1, args.passes + 1):
        print(f"== pass {k}/{args.passes}: {' '.join(cmd[1:])}", flush=True)
        if run_once(cmd):
            print("== every run file written", flush=True)
            return
    print(f"== run files still missing after {args.passes} passes; the same command answers what is missing",
          flush=True)
    sys.exit(1)


if __name__ == "__main__":
    main()
