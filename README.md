# Atlanta fleet planning under delay uncertainty

**When is it worth adding an aircraft to protect the next departure?** This Python project compares fleet assignments and crew pairings for 38 Delta mainline round trips from Atlanta on 12 June 2024. The timetable and monthly traffic come from US DOT records. The fleet, economics and disruption scenarios are illustrative.

## Run locally

Use Python 3.12 in a fresh virtual environment. The small input tables are included. HiGHS runs locally without a commercial solver licence.

```bash
python -m pip install -r requirements.txt
python study.py
python -m unittest -v
python -m streamlit run app.py
```

In the dashboard, change the delay price from **$60 to $150 per minute**, then inspect the aircraft schedule and download a plan. The price changes the optimisation as well as the evaluation. The original [Amsterdam example](AMSTERDAM.md) remains available with the same Pyomo solver stack.

## What changes the decision?

Each row covers the same 76 legs to DCA, JAX, MCO, RDU and TPA. The illustration uses a 35-minute minimum Atlanta turn and 5,000 paired simulated days. Dollar figures are daily contributions after modelled delay charges and **before crew costs**.

| Policy at $60/min | Aircraft | Crew duties | Mean propagated minutes | P95 minutes | Net contribution |
|---|---:|---:|---:|---:|---:|
| Economic | 18 | 23 | 79.6 | 384.2 | $977,408 |
| Fixed buffer (+20 min) | 20 | 25 | 48.5 | 277.0 | $975,196 |
| Delay-aware | 19 | 25 | 58.3 | 330.1 | $975,990 |

The delay-aware plan saves about 21 minutes but gives up $1,418 per day relative to the economic plan. At **$150/min**, reoptimising selects 20 aircraft and 27 duties, saves about 37 minutes and gains $1,352 per day. Four additional crew duties costing more than about $338 each would erase that advantage if all else stayed equal. This comparison concerns the selected flights only. It cannot establish savings for Delta.

## Inputs and reconstruction

Run `python prepare.py` to rebuild the three CSVs from four BTS archives (about 80 MB, cached in data/raw). Exact source URLs and column mapping are in [prepare.py](prepare.py).

- [Reporting Carrier On-Time Performance](https://transtats.bts.gov/Fields.asp?gnoyr_VQ=FGJ), May and June 2024. Match an ATL departure to the same tail's next noncancelled scheduled departure at the spoke that day. Require a direct return, no diversions, 30–120 minutes at the spoke, a total span of at most ten hours and return before midnight. All six airports share Eastern time. Times in schedule.csv are minutes after midnight. Historical tail numbers identify observed pairs only. The model reallocates whole pairs.
- [T-100 Domestic Segment, Data Bank 28DS](https://www.bts.gov/browse-statistical-products-and-data/bts-publications/data-bank-28ds-t-100-domestic-segment-data), July 2022–June 2024. Sum scheduled service (DL, class F) over aircraft types by direction and month. Divide total passengers by performed departures. These are carried loads, a capacity-censored proxy for demand.
- [study.py](study.py) fits gradient boosting to 110 route-months after lag construction. Predictors use prior load, prior three-month mean, year-ago load, prior seats per departure and calendar month. June MAE across ten directions is 4.30 passengers per departure versus 5.77 for the trailing mean. One test month cannot establish general superiority. This retrospective exercise ignores reporting lags.

## Optimisation and evaluation

1. **Sample loads.** Centre planning loads on forecasts and evaluation loads on held-out June averages. Add independent Gaussian daily and leg effects (standard deviations 6 and 15 passengers), round and floor at zero. These spreads are assumptions. Use 1,000 training and 5,000 independent evaluation scenarios with seed 42.
2. **Estimate delay propagation.** A rotation shock is its inbound arrival delay at ATL minus its initial outbound departure delay. Sample one historical date per scenario and resample shocks by spoke within that date, falling back to the same spoke and month if needed. Train on May and evaluate on June excluding the timetable date. For each successive pair on an aircraft, the next departure delay is the positive part of incoming delay plus shock minus ground time beyond 35 minutes. Negative shocks permit recovery. The metric counts only propagated ATL departure minutes.
3. **Assign aircraft.** [models.py](models.py) enumerates feasible daily sequences for each aircraft type. Pyomo and HiGHS select binary sequence variables with exactly one cover per rotation and at most ten aircraft of each type. Each served passenger leg earns $115. A 150/200-seat aircraft costs $6,000/$8,000 per round trip plus $18/$23 per scheduled rotation minute and $1,200 per active aircraft per day. Revenue is capped by seats on each leg. All economic inputs are assumptions.
4. **Compare policies.** Economic maximises mean contribution before delay. Fixed buffer does so with extra scheduled turn time. Both minimise expected delay among economic ties within half a cent. Delay-aware subtracts the mean simulated propagation cost directly in the objective. This is a stochastic expected-value model with no worst-case guarantee. Each policy sees identical evaluation draws. Paired standard errors describe Monte Carlo noise only.
5. **Pair crews afterwards.** Minimise duties covering each rotation once. Allow one or two same-type trips per duty with a 45-minute transfer and a ten-hour span. These illustrative rules omit regulatory, staffing and overnight constraints. Crew delays, cancellations, fleet maintenance, connections, rebooking and the rest of the network are outside the simulation. Path enumeration is intended for small cases.

## Verification

Tests cover forecast leakage, exact turn boundaries, fleet infeasibility, chained delay and recovery, assignment coverage, duty limits, matched scenarios, dashboard interaction and the original exhaustive 4,096-assignment benchmark. The tests refer to the committed inputs. See [test_study.py](test_study.py) for the Atlanta checks.
