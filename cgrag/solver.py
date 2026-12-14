"""The model of Sec. 3.3 (cgrag.beam_model) solved by OR-Tools CP-SAT, from the greedy warm-start."""
import time
from dataclasses import dataclass

import numpy as np

INF = float("inf")


@dataclass
class Round:
    status: str              # optimal, feasible, infeasible, unknown
    values: np.ndarray | None
    bound: float | None


class CpSatSolver:
    """The costs scaled by the model's scale and rounded to integers; the hint, when given, is the start of the
    search. A row a - b <= 0 is stated as the implication a => b (eq. logical). The seconds of a round include the
    stating of the model."""
    name = "cp-sat"

    def __init__(self, time_limit=5.0, threads=8):
        self.time_limit, self.threads = time_limit, threads

    def describe(self):
        return {"solver": self.name, "time_limit_s": self.time_limit, "threads": self.threads}

    def round(self, model, seconds, hint):
        """Solve the model (rows lo <= sum coef * var <= hi over binary variables, cost maximized) within
        `seconds`."""
        from ortools.sat.python import cp_model
        deadline = time.perf_counter() + seconds
        m = cp_model.CpModel()
        v = [m.NewBoolVar("") for _ in range(model.size)]
        for scope, coefs, lo, hi in model.rows:
            if lo == -INF and hi == 0 and len(scope) == 2 and coefs[0] == 1 and coefs[1] == -1:
                m.AddImplication(v[scope[0]], v[scope[1]])
                continue
            expr = cp_model.LinearExpr.WeightedSum([v[i] for i in scope], [int(c) for c in coefs])
            if lo == hi:
                m.Add(expr == int(lo))
            else:
                if lo > -INF:
                    m.Add(expr >= int(lo))
                if hi < INF:
                    m.Add(expr <= int(hi))
        nz = np.flatnonzero(model.cost)
        objective = cp_model.LinearExpr.WeightedSum([v[i] for i in nz],
                                                    [int(round(model.cost[i] * model.scale)) for i in nz])
        m.Maximize(objective)
        if hint is not None:
            for i, val in enumerate(hint):
                m.AddHint(v[i], int(val))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max(deadline - time.perf_counter(), 0.1)
        solver.parameters.num_workers = self.threads
        status = solver.Solve(m)
        if status == cp_model.INFEASIBLE:
            return Round("infeasible", None, None)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return Round("unknown", None, None)
        values = np.array([solver.Value(x) for x in v], dtype=np.int64)
        bound = solver.BestObjectiveBound() / model.scale
        if status == cp_model.OPTIMAL and model.prefer is not None:
            values = self.canonical(m, v, objective, round(solver.ObjectiveValue()), model.prefer, values, deadline)
        return Round("optimal" if status == cp_model.OPTIMAL else "feasible", values, bound)

    def canonical(self, m, v, objective, best, prefer, values, deadline):
        """Of the optima (objective == best), the one of highest sum prefer * var: the workers of the first solve
        return any of tied optima, and the weights make this one unique, so that the same model gives the same
        selection. Solved from `values` within the time left; `values` when its optimum is not proven."""
        from ortools.sat.python import cp_model
        m.Add(objective == best)
        nz = np.flatnonzero(prefer)
        m.Maximize(cp_model.LinearExpr.WeightedSum([v[i] for i in nz], [int(prefer[i]) for i in nz]))
        m.ClearHints()
        for x, val in zip(v, values):
            m.AddHint(x, int(val))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max(deadline - time.perf_counter(), 0.1)
        solver.parameters.num_workers = self.threads
        if solver.Solve(m) != cp_model.OPTIMAL:
            return values
        return np.array([solver.Value(x) for x in v], dtype=np.int64)
