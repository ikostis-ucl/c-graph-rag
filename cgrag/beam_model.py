"""Stage 2 of the paper (Sec. 3.3, candidate scoring and CP-SAT selection) and the query-specific constraints of Sec. 4,
over the kept paths of Stage 1 (cgrag.beam_search).

Edge token costs (Sec. 3.1, eq. budget). The code works with steps in place of edges: a step is one edge, or the edges
through the nameless nodes between two named nodes or nodes of V_Q, which the search takes in one round and the
context writes on one line (cgrag.context). The weight w_s of a step is the most tokens its line can take, written
from either end at any indentation the paths allow, plus one for the line break, so that, like w_e, it does not depend
on the direction in which the context writes the step. `base` is the tokens of the root lines (the sum of omega_i over
V_Q), `capacity` is B + 1 (the last line has no line break), and `room` = capacity - base is the residual budget B_E.
A kept path enters the instance only if its own steps fit in B_E (eq. kept).

Candidate answers (eq. va, rki, score). Of the kept paths P_ij from i in V_Q to j, the best path p*_ij has the highest
pi_p - gamma |p| (ties to the lower index), and r_ij is that value. A named node j outside V_Q that every i reaches is
a candidate answer of V_A. Its probability P_j is the softmax, at temperature T = TEMPERATURE, of the mean r_j of r_ij
over V_Q.

The model (eq. obj to domains), over binary x_p (paths of P_A), y_s (steps) and z_j (candidates):

  maximize    sum_j P_j z_j - eps sum_s w_s y_s                                       (obj)
  subject to  z_j <= sum of x_p over P_ij              for each i in V_Q and j         (answer)
              x_p <= y_s                               for each step s of p            (path)
              sum_s w_s y_s <= B_E                                                     (knap)
              z_j = 0                                  for each j outside V_t          (anstype, Sec. 4.1)
              z_j <= sum of x_p over the paths p to j, of any i, that contain an edge of E_k,
                                                       for each named relation k       (relcov, Sec. 4.2)

eps = RESOLUTION / (B_E + 1): the token term totals less than RESOLUTION, so it only breaks ties between selections of
the same sum of P_j (within RESOLUTION), toward the fewest tokens. P_j comes from p*_ij, but any path of P_ij can pay
z_j. The kept paths that end at no candidate lead to candidates only through the paths that extend them, so they get
no x_p. The context holds the steps of the selected paths that pay a selected candidate.

Selections (select):
  greedy   the greedy warm-start of Sec. 3.3: repeatedly, among the candidates whose missing steps fit, the one of
           highest marginal probability per marginal token, with the steps of its best paths (E*_j). Its marginal
           probability counts every candidate whose best paths these steps complete. With a type t it runs over V_t,
           and with named relations over the candidates whose best paths contain an edge of each E_k. Nothing added
           is removed.
  cp-sat   the model solved by OR-Tools CP-SAT (cgrag.solver) from the greedy selection, within the time limit; the
           greedy selection when the solver returns none better.
"""
import time
from dataclasses import dataclass

import numpy as np

from .beam_search import GAMMA
from .context import step_line
from .graph import count_tokens, node_name
from .nameless import passing

TEMPERATURE = 0.1    # T, of the softmax P_j
RESOLUTION = 1e-9    # sums of P_j that differ by less are ties, broken toward the fewest tokens
INF = float("inf")


@dataclass
class BeamInstance:
    terminals: list         # V_Q, global, in order, without repeats
    paths: np.ndarray       # index in Paths of each path of the instance
    entity: np.ndarray      # global query entity node i of each path
    end: np.ndarray         # global end node of each path
    value: np.ndarray       # pi_p - gamma |p| of each path
    path_steps: list        # local steps of each path, in path order
    steps: list             # (nodes, edges) of each step, global, in the orientation of its first path
    step_len: np.ndarray    # w_s
    order: np.ndarray       # per step: the highest pi_p of a path that ends with it (the order of sibling lines)
    base: int               # tokens of the root lines, the sum of omega_i over V_Q
    capacity: int           # B + 1
    candidates: np.ndarray  # V_A, global
    prize: np.ndarray       # P_j per candidate
    best: list              # per candidate j, the local best path p*_ij of each i, in the order of V_Q
    typed: np.ndarray       # local candidates in V_t, or None when no type is requested
    support: list           # per candidate j, per i in the order of V_Q, the local paths of P_ij
    covers: np.ndarray = None   # bool (paths, m): the path contains an edge of E_k, or None when no relation is named

    @property
    def room(self):
        """B_E."""
        return self.capacity - self.base


def cut(nodes, edges, through):
    """The steps of a path: (nodes, edges) between consecutive nodes that are not passed through."""
    stops = [0] + [i for i in range(1, len(nodes)) if not through[nodes[i]]]
    return [(tuple(nodes[a:b + 1]), tuple(edges[a:b])) for a, b in zip(stops, stops[1:])]


def line_length(graph, nodes, edges, indents):
    """w_s: the most tokens of the line of a step, written from either end at any of the indentations, plus one."""
    def name(v):
        return node_name(graph.node_text[v]) if graph.node_text[v] else "#1"
    lines = [step_line(graph, nodes, edges, name), step_line(graph, nodes[::-1], edges[::-1], name)]
    return max(count_tokens("  " * d + line) for line in lines for d in indents) + 1


def beam_instance(graph, paths, terminals, budget, typed=None, gamma=GAMMA, relations=None):
    """The BeamInstance of the kept paths (cgrag.beam_search.Paths) within budget `budget`; `typed`, the global
    nodes of a requested type, or None; `gamma`, the value lost per edge of a path; `relations`, the sets E_1, ...,
    E_m of global edges of the named relations, or None."""
    terminals = list(dict.fromkeys(int(t) for t in terminals))
    through = passing(graph, terminals)
    base = sum(count_tokens(node_name(graph.node_text[t]) if graph.node_text[t] else "#1") + 1 for t in terminals)
    capacity = budget + 1
    cuts = [cut(paths.path_nodes(c), paths.path_edges(c), through) for c in range(len(paths.length))]
    indents = range(1, max((len(s) for s in cuts), default=1) + 1)
    index, steps, step_len = {}, [], []

    def step_id(nodes, edges):
        key = min(edges, edges[::-1])
        if key not in index:
            index[key] = len(steps)
            steps.append((nodes, edges))
            step_len.append(line_length(graph, nodes, edges, indents))
        return index[key]

    kept, path_steps = [], []                       # eq. kept: the paths whose own steps fit in B_E
    for c in range(len(paths.length)):
        ids = [step_id(n, e) for n, e in cuts[c]]
        if base + sum(step_len[s] for s in set(ids)) <= capacity:
            kept.append(c)
            path_steps.append(np.array(ids, dtype=np.int64))
    used = sorted({int(s) for ids in path_steps for s in ids})
    local = {s: k for k, s in enumerate(used)}
    path_steps = [np.array([local[int(s)] for s in ids], dtype=np.int64) for ids in path_steps]
    steps = [steps[s] for s in used]
    step_len = np.array([step_len[s] for s in used], dtype=np.int64)
    kept = np.array(kept, dtype=np.int64)
    score = paths.score[kept] if len(kept) else np.zeros(0)
    value = score - gamma * paths.length[kept] if len(kept) else np.zeros(0)
    entity = paths.nodes[kept, 0] if len(kept) else np.zeros(0, dtype=np.int64)
    end = paths.end[kept] if len(kept) else np.zeros(0, dtype=np.int64)
    order = np.zeros(len(steps))
    for k, ids in enumerate(path_steps):
        order[ids[-1]] = max(order[ids[-1]], float(score[k]))
    top = {}   # (i, j) -> p*_ij, the local best path (eq. rki)
    for k in range(len(kept)):
        key = (int(entity[k]), int(end[k]))
        if key not in top or value[k] > value[top[key]]:
            top[key] = k
    vq = set(terminals)
    reached = {}
    for (t, v), k in top.items():
        if v not in vq and not graph.unnamed[v]:
            reached.setdefault(v, {})[t] = k
    candidates = sorted(v for v, by in reached.items() if len(by) == len(terminals))   # V_A (eq. va)
    best = [[reached[v][t] for t in terminals] for v in candidates]
    ending = {}
    for k in range(len(kept)):
        ending.setdefault((int(entity[k]), int(end[k])), []).append(k)
    support = [[ending[(t, v)] for t in terminals] for v in candidates]   # P_ij
    a = np.array([np.mean([value[k] for k in ks]) for ks in best])   # the mean r_j, then P_j (eq. score)
    prize = np.exp((a - a.max()) / TEMPERATURE) if len(a) else np.zeros(0)
    prize = prize / prize.sum() if len(a) else prize
    local_typed = None if typed is None else np.array(   # V_A and V_t (Sec. 4.1)
        [j for j, v in enumerate(candidates) if v in typed], dtype=np.int64)
    covers = None if relations is None else np.array(   # p and E_k (Sec. 4.2)
        [[bool(set(paths.path_edges(int(c))) & set(es)) for es in relations] for c in kept],
        dtype=bool).reshape(len(kept), len(relations))
    return BeamInstance(terminals, kept, np.asarray(entity, dtype=np.int64), np.asarray(end, dtype=np.int64),
                        np.asarray(value, dtype=float), path_steps, steps, step_len, order, base, capacity,
                        np.array(candidates, dtype=np.int64), prize, best, local_typed, support, covers)


def covered(bi, paths_of):
    """bool per candidate: the paths paths_of(j) of candidate j contain an edge of each E_k (True when no relation
    is named)."""
    if bi.covers is None:
        return np.ones(len(bi.candidates), dtype=bool)
    return np.array([bi.covers[list(paths_of(j))].any(0).all() for j in range(len(bi.candidates))], dtype=bool)


def allowed(bi):
    """bool per candidate: z_j may be 1 (j in V_t, when a type is requested; a kept path to j contains an edge of
    each E_k, when relations are named)."""
    out = covered(bi, lambda j: {k for ks in bi.support[j] for k in ks})
    if bi.typed is not None:
        typed = np.zeros(len(bi.candidates), dtype=bool)
        typed[bi.typed] = True
        out &= typed
    return out


@dataclass
class BeamModel:
    """The model of Sec. 3.3: binary variables x_p (the paths of P_A, `chosen`), then y_s (steps), then z_j
    (candidates); rows lo <= sum coef * var <= hi; cost per variable, maximized, and its scale (the interface of
    cgrag.solver.CpSatSolver.round)."""
    chosen: np.ndarray      # P_A, the local paths that have a variable x_p
    size: int
    cost: np.ndarray
    rows: list
    scale: float            # the solver rounds cost * scale to integers: a token is one unit
    prefer: np.ndarray | None = None   # integer weights per variable that pick one of tied optima (cgrag.solver)


def build_model(bi):
    chosen = np.array(sorted({k for by in bi.support for ks in by for k in ks}), dtype=np.int64)
    x = {int(k): i for i, k in enumerate(chosen)}
    n_x, n_s, n_u = len(chosen), len(bi.steps), len(bi.candidates)
    y0, u0 = n_x, n_x + n_s
    cost = np.concatenate([np.zeros(n_x), -tie(bi) * bi.step_len, bi.prize]).astype(float)   # eq. obj
    rows = []
    for j, by in enumerate(bi.support):             # eq. answer: z_j <= sum of x_p over P_ij
        for ks in by:
            rows.append(([u0 + j] + [x[k] for k in ks], [1] + [-1] * len(ks), -INF, 0))
    for k, i in x.items():                          # eq. path: x_p <= y_s
        for s in dict.fromkeys(bi.path_steps[k].tolist()):
            rows.append(([i, y0 + s], [1, -1], -INF, 0))
    rows.append((list(range(y0, u0)), [int(w) for w in bi.step_len], -INF, bi.room))   # eq. knap
    ok = allowed(bi)
    for j in np.flatnonzero(~ok):                   # eq. anstype, and z_j = 0 where no kept path covers some E_k
        rows.append(([u0 + int(j)], [1], -INF, 0))
    if bi.covers is not None:                       # eq. relcov
        for j in np.flatnonzero(ok):
            ks = sorted({k for ks in bi.support[j] for k in ks})
            for n in range(bi.covers.shape[1]):
                kn = [x[k] for k in ks if bi.covers[k, n]]
                rows.append(([u0 + int(j)] + kn, [1] + [-1] * len(kn), -INF, 0))
    prefer = np.zeros(n_x + n_s + n_u, dtype=np.int64)
    prefer[:n_x] = np.random.default_rng(0).integers(1, 2**20, n_x)   # fixed weights of the paths: ties unlikely
    return BeamModel(chosen, n_x + n_s + n_u, cost, rows, 1 / tie(bi), prefer)


def tie(bi):
    """eps of eq. obj, the value of a token: RESOLUTION / (B_E + 1), so that the tokens of any selection within the
    budget cost less than RESOLUTION."""
    return RESOLUTION / (bi.room + 1)


def needed(bi):
    """bool (candidates, steps): E*_j, the steps of the best paths of each candidate j."""
    out = np.zeros((len(bi.candidates), len(bi.steps)), dtype=bool)
    for j, ks in enumerate(bi.best):
        for k in ks:
            out[j, bi.path_steps[k]] = True
    return out


@dataclass
class Selection:
    paths: np.ndarray       # local paths selected
    steps: np.ndarray       # bool per step: a step of a selected path
    paid: np.ndarray        # bool per candidate: a path of each entity to it is selected
    status: str
    objective: float
    bound: float | None
    seconds: float
    greedy_seconds: float = 0.0   # of `seconds`, until the greedy selection (the warm-start of cp-sat) is made

    @property
    def gap(self):
        if self.bound is None:
            return None
        return abs(self.bound - self.objective) / max(abs(self.bound), 1e-9)


def selection_of(bi, paid):
    """The paths, steps and paid candidates of the selection of the best paths of the candidates `paid`."""
    paths = np.array(sorted({k for j in np.flatnonzero(paid) for k in bi.best[j]}), dtype=np.int64)
    steps = np.zeros(len(bi.steps), dtype=bool)
    for k in paths:
        steps[bi.path_steps[k]] = True
    if not len(bi.candidates):
        return paths, steps, np.zeros(0, dtype=bool)
    return paths, steps, ~(needed(bi) & ~steps).any(1) & allowed(bi) & covered(bi, lambda j: bi.best[j])


def selection_any(bi, chosen):
    """The paths, steps and paid candidates of the selection of the local paths `chosen`: a candidate is paid when
    each entity has a path to it whose steps are all selected; the selected paths are those that pay."""
    steps = np.zeros(len(bi.steps), dtype=bool)
    for k in chosen:
        steps[bi.path_steps[k]] = True
    whole = {int(k) for k in chosen if steps[bi.path_steps[k]].all()}
    paid = np.array([all(any(k in whole for k in ks) for ks in by) for by in bi.support], dtype=bool) & allowed(bi)
    paid &= covered(bi, lambda j: {k for ks in bi.support[j] for k in ks} & whole)
    paths = sorted({k for j in np.flatnonzero(paid) for ks in bi.support[j] for k in ks if k in whole})
    steps = np.zeros(len(bi.steps), dtype=bool)
    for k in paths:
        steps[bi.path_steps[k]] = True
    return np.array(paths, dtype=np.int64), steps, paid


def value(bi, paid, steps):
    return float(bi.prize[paid].sum() - tie(bi) * bi.step_len[steps].sum())


def greedy(bi):
    """bool per candidate: those the greedy warm-start of Sec. 3.3 selects (module docstring)."""
    need = needed(bi)
    ok = allowed(bi) & covered(bi, lambda j: bi.best[j])
    steps = np.zeros(len(bi.steps), dtype=bool)
    paid = np.zeros(len(bi.candidates), dtype=bool)

    def step():
        best, best_ratio = None, -INF
        room = bi.room - int(bi.step_len[steps].sum())
        for j in np.flatnonzero(ok):
            if paid[j]:
                continue
            new = need[j] & ~steps                  # E*_j minus the steps already selected
            added = int(bi.step_len[new].sum())     # the marginal token cost
            if added > room:
                continue
            # the marginal probability: every candidate whose best paths these steps complete
            gain = bi.prize[ok & ~paid & ~(need & ~(steps | new)).any(1)].sum() - tie(bi) * added
            if gain <= 0:
                continue
            ratio = gain / added if added else INF
            if ratio > best_ratio:
                best, best_ratio = j, ratio
        if best is None:
            return False
        steps[need[best]] = True
        paid[ok & ~(need & ~steps).any(1)] = True
        return True

    while step():
        pass
    return paid


def select(name, solver, bi):
    """The Selection `name`: greedy, or cp-sat (its instance `solver`, cgrag.solver) warm-started from the greedy
    selection."""
    start = time.perf_counter()
    made = start                # when the greedy selection is made

    def result(chosen, status, bound):
        paths, steps, paid = selection_any(bi, chosen)
        end = time.perf_counter()
        return Selection(paths, steps, paid, status, value(bi, paid, steps), bound, end - start,
                         (end if status in ("greedy", "infeasible") else made) - start)

    if bi.base > bi.capacity:
        return result([], "infeasible", None)
    gpaid = greedy(bi)
    gpaths, gsteps, gpaid = selection_of(bi, gpaid)
    made = time.perf_counter()
    if name == "greedy" or not len(bi.candidates):
        return result(gpaths, "greedy", None)
    model = build_model(bi)
    chosen = np.zeros(len(model.chosen), dtype=np.int64)
    chosen[np.isin(model.chosen, gpaths)] = 1
    hint = np.concatenate([chosen, gsteps, gpaid]).astype(np.int64)   # the greedy selection as the warm-start
    r = solver.round(model, solver.time_limit, hint)
    found = [np.asarray(v, dtype=np.int64) for v in (r.values, hint) if v is not None]
    values = max(found, key=lambda v: float(model.cost @ v))   # the solver's on a tie
    done = r.values is not None and (
        r.status == "optimal" or (r.bound is not None and
                                  float(model.cost @ values) > r.bound - 1 / model.scale))   # within one unit of the solver's integers
    return result(model.chosen[values[:len(model.chosen)].astype(bool)], "optimal" if done else "feasible", r.bound)


def context_of(graph, bi, sel):
    """The context of a selection (cgrag.context.tree_context)."""
    from .context import tree_context
    ks = np.flatnonzero(sel.steps)
    return tree_context(graph, bi.terminals, [bi.steps[k] for k in ks], bi.order[ks])
