"""Plan out-and-back rotations from one hub. All time values are UTC minutes."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def minutes(value):
    h, m = map(int, value.split(":"))
    return 60 * h + m


with Path(__file__).with_name("rotations.csv").open() as f:
    rows = list(csv.DictReader(f))

START = np.array([minutes(r["start"]) for r in rows])
END = np.array([minutes(r["return_time"]) for r in rows])
MEAN = np.array([[int(r["out_mean"]), int(r["in_mean"])] for r in rows])
FARE = np.array([int(r["fare"]) for r in rows])
COST = np.array([[int(r["small_cost"]), int(r["large_cost"])] for r in rows])
SEATS = np.array([110, 180])
FLEET = (2, 2)


def sample(days, seed):
    """Independent comparable days with a shared daily demand shock."""
    rng = np.random.default_rng(seed)
    daily = rng.normal(0, 10, (days, 1, 1))
    noise = rng.normal(0, 19, (days, len(rows), 2))
    return np.maximum(0, np.rint(MEAN + daily + noise)).astype(int)


def scores(demand):
    """Expected contribution by rotation and type, before crew costs."""
    served = np.minimum(demand[..., None], SEATS).sum(axis=2)
    return served.mean(axis=0) * FARE[:, None] - COST


def occupancy(turn):
    if turn < 0:
        raise ValueError("Turn time must be nonnegative")
    # Occupancy can only increase at a departure. Exact turn time is allowed.
    t = START[:, None]
    return ((START <= t) & (t < END + turn)).astype(int)


def assign(value, fleet=FLEET, turn=35):
    """One binary per rotation. 1 uses a large aircraft, 0 a small one."""
    active = occupancy(turn)
    lower = active.sum(axis=1) - fleet[0]
    result = milp(value[:, 0] - value[:, 1], integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(active, lower, fleet[1]),
                  options={"mip_rel_gap": 0.0})
    if not result.success:
        raise ValueError(result.message)
    return np.rint(result.x).astype(int)


def tails(plan, fleet=FLEET, turn=35):
    """Construct a physical aircraft schedule independently of the MILP."""
    free = [[0] * n for n in fleet]
    ids = [""] * len(plan)
    for i in np.argsort(START):
        k = plan[i]
        j = int(np.argmin(free[k]))
        if free[k][j] > START[i]:
            raise ValueError("Double-booked aircraft")
        free[k][j] = END[i] + turn
        ids[i] = "SL"[k] + str(j + 1)
    return ids


def pair_crews(plan, limit=600, transfer=45):
    """Cover every rotation with one same-type hub duty of at most two trips."""
    duties = [(i,) for i in range(len(plan)) if END[i] - START[i] <= limit]
    duties += [(i, j) for i in range(len(plan)) for j in range(len(plan))
               if plan[i] == plan[j] and END[i] + transfer <= START[j]
               and END[j] - START[i] <= limit]
    if not duties:
        raise ValueError("No feasible duties")
    cover = [[int(i in d) for d in duties] for i in range(len(plan))]
    result = milp(np.ones(len(duties)), integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(cover, 1, 1))
    if not result.success:
        raise ValueError(result.message)
    return [d for d, used in zip(duties, result.x) if used > 0.5]


def evaluate(plan, demand):
    spill = np.maximum(demand - SEATS[plan][None, :, None], 0)
    revenue = ((demand - spill).sum(axis=2) * FARE).sum(axis=1)
    cost = COST[np.arange(len(plan)), plan].sum()
    return revenue - cost, spill.sum(axis=(1, 2))


def run(turn=35):
    history, test = sample(60, 42), sample(10000, 43)
    plans = {"Mean forecast": assign(scores(history.mean(axis=0, keepdims=True)), turn=turn),
             "Scenarios": assign(scores(history), turn=turn)}
    results = {}
    for name, plan in plans.items():
        aircraft = tails(plan, turn=turn)
        duties = pair_crews(plan)
        margin, spill = evaluate(plan, test)
        results[name] = margin
        print(f"{name}: EUR {margin.mean():,.0f}/day | {spill.mean():.1f} unserved/day | "
              f"{len(duties)} duties | 5th percentile EUR {np.percentile(margin, 5):,.0f}")
        print("  Aircraft:", *aircraft)
        if name == "Scenarios":
            print("UTC          Trip         Tail  Duty")
            for i, r in enumerate(rows):
                duty = next(j for j, d in enumerate(duties, 1) if i in d)
                print(f"{r['start']}-{r['return_time']}  AMS-{r['city']}-AMS  {aircraft[i]}    {duty}")
    delta = results["Scenarios"] - results["Mean forecast"]
    print(f"Paired difference EUR {delta.mean():+.1f}/day | "
          f"win rate {(delta > 0).mean():.1%} | Monte Carlo SE {delta.std(ddof=1)/np.sqrt(len(delta)):.1f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turn", type=int, default=35, help="Hub turnaround in minutes")
    run(parser.parse_args().turn)
