"""Checks outside the agent and the optimizer. Contribution excludes crew costs."""

from dataclasses import dataclass

import numpy as np

from study import FLEET, SEATS


@dataclass(frozen=True)
class Goal:
    delay_reduction_pct: float = 20
    extra_aircraft: int = 1
    max_loss_pct: float = 1

    def __post_init__(self):
        for value in (self.delay_reduction_pct, self.max_loss_pct):
            if type(value) not in (int, float) or not 0 <= value <= 100:
                raise ValueError("Percentages must be between 0 and 100")
        if type(self.extra_aircraft) is not int or not 0 <= self.extra_aircraft <= sum(
            FLEET
        ):
            raise ValueError("Extra aircraft must be a nonnegative integer up to 20")


def check_schedule(source, plan, cap, buffer=0, protected=()):
    """Recheck the actual output table, including the downstream crew pairing."""
    if not plan[source.columns].equals(source) or plan.isna().any().any():
        raise ValueError("Incomplete or changed rotation coverage")
    counts = [0, 0]
    for name, group in plan.groupby("aircraft"):
        if not name or name[0] not in "SL":
            raise ValueError("Unknown aircraft")
        kind = "SL".index(name[0])
        counts[kind] += 1
        if not (group.seats == SEATS[kind]).all():
            raise ValueError("Aircraft capacity mismatch")
        for i, j in zip(group.index, group.index[1:]):
            turn = max(35 + buffer, 55 if i in protected else 0)
            if plan.at[j, "start"] - plan.at[i, "finish"] < turn:
                raise ValueError("Insufficient turnaround")
    if sum(counts) > cap or any(n > k for n, k in zip(counts, FLEET)):
        raise ValueError("Fleet limit exceeded")
    for _, duty in plan.groupby("duty"):
        if (
            len(duty) > 2
            or duty.seats.nunique() != 1
            or duty.finish.max() - duty.start.min() > 600
            or (len(duty) == 2 and duty.start.iloc[1] - duty.finish.iloc[0] < 45)
        ):
            raise ValueError("Invalid crew duty")


def assess(goal, base, candidate):
    """Use the same economic assumptions and paired draws for both plans."""
    if not np.isfinite([*base, *candidate]).all() or base.net <= 0 or base.minutes <= 0:
        raise ValueError("Nonfinite metrics or invalid economic baseline")
    reduction = 100 * (1 - candidate.minutes / base.minutes)
    loss = 100 * (1 - candidate.net / base.net)
    extra = int(candidate.aircraft - base.aircraft)
    gaps = {
        "delay_pp": max(0.0, goal.delay_reduction_pct - reduction),
        "loss_pp": max(0.0, loss - goal.max_loss_pct),
        "aircraft": max(0, extra - goal.extra_aircraft),
    }
    return {
        "delay_reduction_pct": float(reduction),
        "loss_pct": float(loss),
        "extra_aircraft": extra,
        "gaps": gaps,
        "passed": all(v <= 1e-9 for v in gaps.values()),
    }
