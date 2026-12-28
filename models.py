"""Binary set partitioning models shared by the ATL and AMS examples."""

from itertools import combinations, pairwise

import numpy as np
import pyomo.environ as p


class InfeasiblePlan(ValueError):
    """A proven conflict with the scheduling constraints."""


def solve(model):
    opt = p.SolverFactory("highs")
    result = opt.solve(model, load_solutions=False, options={"mip_rel_gap": 0.0})
    if result.solver.termination_condition == p.TerminationCondition.infeasible:
        raise InfeasiblePlan("No schedule meets the planning constraints")
    if not p.check_optimal_termination(result):
        raise ValueError(f"No optimal plan: {result.solver.termination_condition}")
    model.solutions.load_from(result)


def partition(n, choices):
    model = p.ConcreteModel()
    model.use = p.Var(range(len(choices)), domain=p.Binary)
    model.cover = p.ConstraintList()
    for i in range(n):
        candidates = [model.use[j] for j, trip in enumerate(choices) if i in trip]
        if not candidates:
            raise InfeasiblePlan(f"No feasible cover for rotation {i}")
        model.cover.add(sum(candidates) == 1)
    return model


def crew(start, finish, plan, limit=600, transfer=45):
    duties = [(i,) for i in range(len(plan)) if finish[i] - start[i] <= limit]
    duties += [
        (i, j)
        for i, j in combinations(np.argsort(start), 2)
        if plan[i] == plan[j]
        and finish[i] + transfer <= start[j]
        and finish[j] - start[i] <= limit
    ]
    m = partition(len(plan), duties)
    m.count = p.Objective(expr=sum(m.use.values()))
    solve(m)
    return [d for j, d in enumerate(duties) if p.value(m.use[j]) > 0.5]


def paths(start, finish, turn):
    """Enumerate one aircraft's feasible sequences in a small sorted timetable."""

    def extend(prefix):
        yield prefix
        i = prefix[-1]
        for j in range(i + 1, len(start)):
            if start[j] >= finish[i] + turn:
                yield from extend(prefix + (j,))

    return [path for i in range(len(start)) for path in extend((i,))]


def propagate(path, start, finish, shocks, minimum=35):
    """Total knock-on departure delay per simulated day, in minutes."""
    late = np.zeros(len(shocks))
    total = np.zeros_like(late)
    for i, j in pairwise(path):
        slack = start[j] - finish[i] - minimum
        late = np.maximum(0, late + shocks[:, i] - slack)
        total += late
    return total


def fleet_plan(
    start,
    finish,
    margins,
    shocks,
    fleet,
    buffer,
    price,
    activation,
    *,
    max_aircraft=None,
    protected=(),
):
    """Protected inbound trips require a 55-minute turn before reuse."""
    feasible = paths(start, finish, 35 + buffer)
    if protected:
        feasible = [
            path
            for path in feasible
            if all(
                i not in protected or start[j] - finish[i] >= 55
                for i, j in pairwise(path)
            )
        ]
    delay = [propagate(path, start, finish, shocks).mean() for path in feasible]
    choices = [(k, j) for k in range(len(fleet)) for j in range(len(feasible))]
    m = partition(len(start), [feasible[j] for k, j in choices])
    if max_aircraft is not None:
        m.cap = p.Constraint(expr=sum(m.use.values()) <= max_aircraft)
    m.available = p.ConstraintList()
    for k, count in enumerate(fleet):
        m.available.add(
            sum(m.use[a] for a, (t, j) in enumerate(choices) if t == k) <= count
        )
    m.contribution = p.Expression(
        expr=sum(
            m.use[a] * (sum(margins[i, k] for i in feasible[j]) - activation)
            for a, (k, j) in enumerate(choices)
        )
    )
    m.delay = p.Expression(
        expr=sum(m.use[a] * delay[j] for a, (k, j) in enumerate(choices))
    )
    m.score = p.Objective(expr=m.contribution - price * m.delay, sense=p.maximize)
    solve(m)
    if price == 0:
        # Give nominal plans the best reliability among economic ties.
        m.floor = p.Constraint(expr=m.contribution >= p.value(m.contribution) - 0.005)
        m.score.deactivate()
        m.tie_break = p.Objective(expr=m.delay)
        solve(m)
    return [
        (k, feasible[j]) for a, (k, j) in enumerate(choices) if p.value(m.use[a]) > 0.5
    ]
