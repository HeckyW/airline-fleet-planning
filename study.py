"""Reproducible, paired Atlanta policy comparison."""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from models import crew, fleet_plan, propagate
from prepare import DATA

SEATS = np.array([150, 200])
ACTIVATION = 1200
FLEET = (10, 10)
FARE = 115


def forecast(loads):
    df = loads.sort_values(["origin", "dest", "year", "month"]).copy()
    df["observed"] = df.passengers / df.trips
    series = df.groupby(["origin", "dest"])["observed"]
    df["lag"] = series.shift()
    df["baseline"] = series.transform(lambda x: x.shift().rolling(3).mean())
    df["year_ago"] = series.shift(12)
    df["capacity_lag"] = (df.seats / df.trips).groupby([df.origin, df.dest]).shift()
    df = df.dropna()
    holdout = (df.year == 2024) & (df.month == 6)
    features = ["lag", "baseline", "year_ago", "capacity_lag", "month"]
    reg = GradientBoostingRegressor(n_estimators=60, max_depth=2, random_state=42)
    reg.fit(df.loc[~holdout, features], df.loc[~holdout, "observed"])
    test = df[holdout].copy()
    test["boosted"] = reg.predict(test[features])
    return test.set_index(["origin", "dest"])[["baseline", "boosted", "observed"]]


def sample_shocks(df, cities, days, rng):
    # All rotations in a scenario share one historical date. Sample with
    # replacement within spoke-day, falling back to spoke-month when missing.
    dates = rng.choice(sorted(df.date.unique()), days)
    out = np.empty((days, len(cities)))
    groups = df.groupby(["city", "date"]).overrun.apply(np.array).to_dict()
    for city in sorted(set(cities)):
        pool = df.loc[df.city == city, "overrun"].to_numpy()
        if not len(pool):
            raise ValueError(f"No historical shocks for {city}")
        cols = np.flatnonzero(cities == city)
        for date in np.unique(dates):
            idx = np.flatnonzero(dates == date)
            out[np.ix_(idx, cols)] = rng.choice(
                groups.get((city, date), pool), (len(idx), len(cols))
            )
    return out


def demand(fc, cities, method, days, rng):
    means = np.array(
        [[fc.loc[("ATL", c), method], fc.loc[(c, "ATL"), method]] for c in cities]
    )
    common = rng.normal(0, 6, (days, 1, 1))
    noise = rng.normal(0, 15, (days, len(cities), 2))
    return np.maximum(0, np.rint(means + common + noise))


def economics(start, finish, train_pax):
    cost = 2 * np.array([3000, 4000]) + (finish - start)[:, None] * np.array([18, 23])
    margins = (
        FARE * np.minimum(train_pax[..., None], SEATS).sum(axis=2).mean(axis=0) - cost
    )
    return cost, margins


def evaluate(schedule, plans, cost, test, pax, price):
    """Compare on paired days before crew costs. The first plan is the reference."""
    start, finish = schedule.start.to_numpy(), schedule.finish.to_numpy()
    days = len(test)
    records, assignments = [], {}
    reference = None
    for label, paths in plans.items():
        table = schedule.copy()
        table["aircraft"] = ""
        types = np.zeros(len(start), dtype=int)
        delay = np.zeros(days)
        for j, (k, path) in enumerate(paths, 1):
            table.loc[list(path), "aircraft"] = f"{'SL'[k]}{j:02}"
            types[list(path)] = k
            delay += propagate(path, start, finish, test)
        duties = crew(start, finish, types)
        for j, duty in enumerate(duties, 1):
            table.loc[list(duty), "duty"] = j
        table["duty"] = table.duty.astype(int)
        table["seats"] = SEATS[types]
        assignments[label] = table
        spill = np.maximum(0, pax - SEATS[types][None, :, None]).sum(axis=(1, 2))
        operating = cost[np.arange(len(start)), types].sum() + ACTIVATION * len(paths)
        gross = FARE * (pax.sum(axis=(1, 2)) - spill) - operating
        net = gross - price * delay
        if reference is None:
            reference = net
        diff = net - reference
        records.append(
            {
                "policy": label,
                "aircraft": len(paths),
                "duties": len(duties),
                "spill": spill.mean(),
                "minutes": delay.mean(),
                "p95_minutes": np.percentile(delay, 95),
                "before_delay": gross.mean(),
                "net": net.mean(),
                "gain": diff.mean(),
                "paired_se": diff.std() / np.sqrt(days),
            }
        )
    return pd.DataFrame(records).set_index("policy"), assignments


def study(price=60, buffer=20, method="boosted", days=5000, seed=42):
    if price < 0 or buffer < 0 or days < 1 or method not in ("baseline", "boosted"):
        raise ValueError("Invalid planning settings")
    schedule = pd.read_csv(DATA / "schedule.csv")
    shocks = pd.read_csv(DATA / "shocks.csv")
    fc = forecast(pd.read_csv(DATA / "loads.csv"))
    start, finish, cities = (
        schedule[c].to_numpy() for c in ("start", "finish", "city")
    )
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    train = sample_shocks(
        shocks[shocks.date.str.startswith("2024-05")], cities, 1000, streams[0]
    )
    train_pax = demand(fc, cities, method, 1000, streams[1])
    cost, margins = economics(start, finish, train_pax)
    cases = {"Economic": (0, 0), "Fixed buffer": (buffer, 0), "Delay-aware": (0, price)}
    plans = {
        label: fleet_plan(start, finish, margins, train, FLEET, b, w, ACTIVATION)
        for label, (b, w) in cases.items()
    }
    # June values enter the simulation only after all assignments are fixed.
    test = sample_shocks(
        shocks[shocks.date.str.startswith("2024-06")], cities, days, streams[2]
    )
    pax = demand(fc, cities, "observed", days, streams[3])
    scores, tables = evaluate(schedule, plans, cost, test, pax, price)
    return scores, tables, fc


if __name__ == "__main__":
    result, tables, predictions = study()
    print(result.round(2).to_string())
    print("June MAE per departure")
    print(
        predictions[["baseline", "boosted"]]
        .sub(predictions.observed, axis=0)
        .abs()
        .mean()
    )
