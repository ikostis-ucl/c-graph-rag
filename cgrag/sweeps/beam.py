"""The sweep of the beam width (paths kept per entity and step) and the hub limit (edges followed at a node with more):
one run of cgrag.run per (width, hub), at the budgets BUDGETS with CP-SAT, each answered by the generator and written as
cgrag.run writes it (the run file name carries -w<width> and -h<hub> when they differ from the defaults).

    uv run python -m cgrag.sweeps.beam --dataset cwq-eval [--budget 50 75 ...] [--passes 3] [--data DIR]

The growth time grows with the texts scored, about width x min(degree, hub) per step. ORDER runs the settings on the
two axes through width 50 and hub 200 (widths at hub 200, hubs at width 50) first, cheapest first, then the rest of the grid,
cheapest first. The cost of each, relative to the default, was estimated on 150 cwq-eval questions by the texts
scored with a stand-in scorer (2026-12-04); the default takes 13.9 s per question, so the axes take about 28 h and
the whole grid about 4 days on the VM.

Each setting grows every question once (cached, data/cache/beam/), and its runs at the other budgets read the cached
growth. A setting whose run files are still missing after --passes passes is left for a later run of the same command
(which answers only what is missing), and the sweep goes on to the next.
"""
import argparse
import sys

from .gamma import run_once

BUDGETS = [50, 75, 125, 250, 500]
WIDTHS = [5, 25, 50, 100, 200]
HUBS = [50, 100, 200, 400, 800]
COST = {(5, 50): 0.10, (5, 100): 0.13, (5, 200): 0.19, (5, 400): 0.26, (5, 800): 0.36,
        (25, 50): 0.35, (25, 100): 0.45, (25, 200): 0.59, (25, 400): 0.79, (25, 800): 1.01,
        (50, 50): 0.60, (50, 100): 0.78, (50, 200): 1.00, (50, 400): 1.30, (50, 800): 1.69,
        (100, 50): 0.96, (100, 100): 1.32, (100, 200): 1.69, (100, 400): 2.21, (100, 800): 2.84,
        (200, 50): 1.55, (200, 100): 2.07, (200, 200): 2.77, (200, 400): 3.72, (200, 800): 4.85}
AXES = sorted({(w, 200) for w in WIDTHS} | {(50, h) for h in HUBS}, key=COST.get)
ORDER = AXES + sorted((s for s in COST if s not in AXES), key=COST.get)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--budget", type=int, nargs="+", default=BUDGETS)
    p.add_argument("--solver", nargs="+", default=["cp-sat"])
    p.add_argument("--passes", type=int, default=3, help="the most runs of each setting")
    p.add_argument("--data")
    args = p.parse_args()
    missing = []
    for k, (width, hub) in enumerate(ORDER, 1):
        cmd = [sys.executable, "-m", "cgrag.run", "--dataset", args.dataset, "--budget", *map(str, args.budget),
               "--solver", *args.solver, "--width", str(width), "--hub", str(hub)] \
            + (["--data", args.data] if args.data else [])
        for n in range(1, args.passes + 1):
            print(f"== setting {k}/{len(ORDER)} width {width} hub {hub}, pass {n}/{args.passes}: "
                  f"{' '.join(cmd[1:])}", flush=True)
            if run_once(cmd):
                print(f"== width {width} hub {hub}: every run file written", flush=True)
                break
        else:
            missing.append((width, hub))
            print(f"== width {width} hub {hub}: run files still missing after {args.passes} passes", flush=True)
    if missing:
        print(f"== settings with run files missing: {missing}; the same command answers what is missing", flush=True)
        sys.exit(1)
    print("== every setting done", flush=True)


if __name__ == "__main__":
    main()
