"""Bounded fleet policy experiments. June is evaluated only after selection."""

import argparse
from dataclasses import asdict

import numpy as np
import pandas as pd

import agent
import history
from models import InfeasiblePlan, fleet_plan
from study import (
    ACTIVATION,
    DATA,
    FLEET,
    demand,
    economics,
    evaluate,
    forecast,
    sample_shocks,
)
from validation import Goal, assess, check_schedule

OPTIONS = {
    "priced": "Include the assumed price of expected propagation in the objective.",
    "buffer": "Require 15 extra minutes on all turns, maximizing pre-delay contribution.",
    "targeted": "Require 20 extra minutes after high-risk inbound trips only.",
    "stress": "Price expected delay on the worst quarter of training days by total positive overrun.",
    "hybrid": "Price delay on all training days and enforce the targeted buffer.",
}


def scenarios(shocks, cities, fc, method, days, streams):
    return (
        sample_shocks(shocks, cities, days, streams[0]),
        demand(fc, cities, method, days, streams[1]),
    )


def select(attempts):
    # Favor meeting the fleet and contribution constraints, then minimize delay gap.
    valid = [a for a in attempts if not a.get("infeasible")]
    return min(
        valid,
        key=lambda a: (
            not a["passed"],
            a["gaps"]["loss_pp"],
            a["gaps"]["delay_pp"],
            a["loss_pct"],
        ),
    )


DEFAULT_GOAL = Goal()


def run(goal=DEFAULT_GOAL, *, mode="offline", budget=5, days=5000, seed=42, price=60):
    if (
        mode not in ("codex", "offline")
        or not isinstance(goal, Goal)
        or type(budget) is not int
        or not 1 <= budget <= len(OPTIONS)
        or type(days) is not int
        or not 1 <= days <= 20000
        or type(seed) is not int
        or seed < 0
        or not 0 < price <= 250
    ):
        raise ValueError("Invalid run settings")
    propose = agent.codex if mode == "codex" else agent.offline
    schedule = pd.read_csv(DATA / "schedule.csv")
    shocks = pd.read_csv(DATA / "shocks.csv")
    fc = forecast(pd.read_csv(DATA / "loads.csv"))
    start, finish, cities = (
        schedule[c].to_numpy() for c in ("start", "finish", "city")
    )
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(6)]
    may = shocks[shocks.date.str.startswith("2024-05")]
    early = may.date < "2024-05-22"
    train, loads = scenarios(may[early], cities, fc, "boosted", 1000, streams[:2])
    feedback = scenarios(may[~early], cities, fc, "boosted", days, streams[2:4])
    cost, margins = economics(start, finish, loads)
    base = fleet_plan(start, finish, margins, train, FLEET, 0, 0, ACTIVATION)
    cap = min(sum(FLEET), len(base) + goal.extra_aircraft)
    positive = train.clip(min=0)
    # Pool by spoke to avoid selecting individual rotations on Monte Carlo noise.
    risk = {c: float(positive[:, cities == c].mean()) for c in sorted(set(cities))}
    worst = max(risk, key=risk.get)
    protected = set(np.flatnonzero(cities == worst))
    stress = train[
        np.argsort(positive.sum(axis=1), kind="stable")[-(len(train) // 4) :]
    ]
    options = OPTIONS.copy()
    for name in ("priced", "stress", "hybrid"):
        options[name] += f" Delay price: ${price:g}/minute."
    for name in ("targeted", "hybrid"):
        options[name] += f" Highest mean positive inbound overrun: {worst}."
    policies = {
        "priced": (train, 0, price, ()),
        "buffer": (train, 15, 0, ()),
        "targeted": (train, 0, 0, protected),
        "stress": (stress, 0, price, ()),
        "hybrid": (train, 0, price, protected),
    }
    plans = {"economic": base}
    scores, tables_frozen = evaluate(schedule, plans, cost, *feedback, price)
    check_schedule(schedule, tables_frozen["economic"], cap)
    baseline = scores.loc["economic"]
    attempts = [
        dict(
            strategy="economic",
            reason="Reference plan",
            metrics=baseline.to_dict(),
            **assess(goal, baseline, baseline),
        )
    ]
    report = {
        "mode": mode,
        "seed": seed,
        "days": days,
        "price": price,
        "budget": budget,
        "goal": asdict(goal),
        "inputs": history.input_hashes(),
        "aircraft_cap": cap,
        "protected_spoke": str(worst),
        "attempts": attempts,
    }
    stop = "budget_exhausted"
    for _ in range(budget):
        if attempts[-1]["passed"]:
            break
        try:
            choice, reason = propose(goal, attempts, options.copy())
            if (
                not isinstance(choice, str)
                or choice not in options
                or not isinstance(reason, str)
                or not 1 <= len(reason.strip()) <= 240
            ):
                raise agent.AgentError(
                    "Invalid or repeated strategy, or invalid justification"
                )
        except agent.AgentError as exc:
            # Never silently change to another agent or release a test result on failure.
            return dict(report, stop="agent_error", error=str(exc)), None
        options.pop(choice)
        fit, buffer, weight, protect = policies[choice]
        attempt = {"strategy": choice, "reason": reason}
        attempts.append(attempt)
        try:
            plan = fleet_plan(
                start,
                finish,
                margins,
                fit,
                FLEET,
                buffer,
                weight,
                ACTIVATION,
                max_aircraft=cap,
                protected=protect,
            )
            score, table = evaluate(
                schedule, {"economic": base, choice: plan}, cost, *feedback, price
            )
        except InfeasiblePlan as exc:
            attempt.update(infeasible=True, error=str(exc), passed=False)
            continue
        check_schedule(schedule, table[choice], cap, buffer, protect)
        plans[choice] = plan
        tables_frozen[choice] = table[choice]
        metrics = score.loc[choice]
        attempt.update(metrics=metrics.to_dict(), **assess(goal, baseline, metrics))

    winner = select(attempts)
    name = winner["strategy"]
    if winner["passed"]:
        stop = "validation_passed"
    elif not options:
        stop = "strategies_exhausted"
    # Freeze BOTH schedules before constructing any June evaluation scenarios.
    frozen = {"economic": base, name: plans[name]}
    june = shocks[shocks.date.str.startswith("2024-06")]
    final = scenarios(june, cities, fc, "observed", days, streams[4:])
    results, tables = evaluate(schedule, frozen, cost, *final, price)
    check = assess(goal, results.loc["economic"], results.loc[name])
    if any(not tables[k].equals(tables_frozen[k]) for k in frozen):
        raise ValueError("Selected schedule changed during evaluation")
    report.update(
        stop=stop,
        selected=name,
        validation_passed=winner["passed"],
        june=results.to_dict("index"),
        june_check=check,
        recommended=bool(winner["passed"] and check["passed"]),
    )
    return report, tables[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=["offline", "codex"], default="offline")
    parser.add_argument(
        "--request", help="Extract a goal with Codex and ask for confirmation"
    )
    parser.add_argument(
        "--delay", type=float, help="Minimum reduction in mean delay (%%)"
    )
    parser.add_argument("--extra", type=int, help="Maximum additional aircraft")
    parser.add_argument("--loss", type=float, help="Maximum contribution loss (%%)")
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument(
        "--price",
        type=float,
        default=60,
        help="USD per minute, greater than 0 and at most 250",
    )
    parser.add_argument("--report", help="Save a JSON audit file")
    args = parser.parse_args()
    try:
        if args.request is not None:
            if args.agent != "codex" or any(
                x is not None for x in (args.delay, args.extra, args.loss)
            ):
                parser.error(
                    "--request requires --agent codex and replaces --delay/--extra/--loss"
                )
            goal = agent.parse_goal(args.request)
            print(
                "Confirm limits relative to economic (contribution before crew costs):",
                goal,
            )
            if input("Run with these limits? [y/N] ").strip().lower() != "y":
                return
        else:
            goal = Goal(
                20 if args.delay is None else args.delay,
                1 if args.extra is None else args.extra,
                1 if args.loss is None else args.loss,
            )
        report, _ = run(goal, mode=args.agent, budget=args.budget, price=args.price)
    except (ValueError, agent.AgentError) as exc:
        parser.error(str(exc))
    if args.report:
        history.save(args.report, report)
    print(history.encode(report))
    if report["stop"] == "agent_error":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
