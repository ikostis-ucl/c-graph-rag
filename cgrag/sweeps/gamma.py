"""The sweep of gamma, the value lost per edge of a path in the beam search (p - gamma * length): one run of cgrag.run
per gamma and solver, at the budgets given and one beam width and hub, each answered by the generator and written as
cgrag.run writes it.

    uv run python -m cgrag.sweeps.gamma --dataset cwq-eval [--budget 500 ...] [--width 25] [--hub 200]
        [--solver cp-sat ...] [--gamma 0 0.025 ...] [--passes 3] [--data DIR]

The growth does not depend on gamma: the first run grows every question (scored by the
cross-encoder) and the runs of the other gammas read the cached growth. A question the generator fails to answer, or
a run that stops on an error, leaves its run file unwritten; the sweep is then run again, which answers only what is
missing, until every run file is written or after --passes passes.

Result, cwq-eval (898 questions), B = 500, run 2026-11-10 (results/*20261110-110710* and *-114642* in
c-graph-rag-eval). Judged accuracy, %:

    gamma     0     0.025  0.05  0.075  0.1   0.125  0.15  0.2   0.3
    cp-sat    70.2  70.9   72.1  72.6   71.5  72.3   71.3  71.8  71.8
    greedy    71.7  70.5   71.2  71.8   71.8  71.8   72.3  72.6  71.9

The penalty is worth keeping. With CP-SAT and gamma = 0 the context holds every gold answer of a question less often
(64% of the questions against 72% for any gamma from 0.05 up), and judged accuracy is lower: gamma 0.075 is right on
56 questions where gamma 0 is wrong, the reverse on 34 (sign test p = 0.03). Above 0, every gamma from 0.05 to 0.3 is
the same within noise (cp-sat 0.075 against 0.1: p = 0.22; greedy 0.1 against 0.2: p = 0.48), so 0.1 is kept as the
default. Greedy shows no clear effect of gamma (0 against 0.2: p = 0.48). Tokens (432-435) and retrieval time
(13.9 s) do not change with gamma, and at every gamma CP-SAT proved optimal the selection of every question with a
candidate answer (2 questions have none). Only B = 500 was swept; other budgets are untested.
"""
import argparse
import subprocess
import sys

from cgrag.beam_search import Beam

GAMMAS = [0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3]
UNFINISHED = "no run file written"   # printed by cgrag.run for a run with unanswered questions


def command(args):
    cmd = [sys.executable, "-m", "cgrag.run", "--dataset", args.dataset, "--budget", *map(str, args.budget),
           "--width", str(args.width), "--hub", str(args.hub), "--solver", *args.solver, "--gamma", *map(str, args.gamma)]
    return cmd + (["--data", args.data] if args.data else [])


def run_once(cmd):
    """Run cmd, echoing its output; True when it ended with every run file written."""
    unfinished = False
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            unfinished |= UNFINISHED in line
    return proc.returncode == 0 and not unfinished


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--budget", type=int, nargs="+", default=[500])
    p.add_argument("--width", type=int, default=Beam.width, help="paths kept per entity and step")
    p.add_argument("--hub", type=int, default=Beam.hub, help="edges followed at a node with more")
    p.add_argument("--solver", nargs="+", default=["cp-sat"])
    p.add_argument("--gamma", type=float, nargs="+", default=GAMMAS)
    p.add_argument("--passes", type=int, default=3, help="the most runs of the whole sweep")
    p.add_argument("--data")
    args = p.parse_args()
    cmd = command(args)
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
