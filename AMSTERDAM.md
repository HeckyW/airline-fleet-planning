# What does five more minutes on the ground cost?

A small airline planning study using **Python, Pyomo and HiGHS**. Four aircraft cover 24 legs from Amsterdam. How does changing the minimum turnaround at the hub affect seat capacity, daily contribution and crew duties?

**At 40 minutes, the aircraft back from Berlin at 09:00 can fly to Oslo at 09:40. At 45 minutes it cannot.** Oslo can still use a large aircraft, but the replanned morning schedule gives smaller aircraft to Berlin and Vienna. Across the day, the new plan leaves about 119 more passenger requests unserved and earns €4,663 less before crew costs. It also needs one fewer crew duty.

![Aircraft rotations from Amsterdam under 40 and 45 minute turnaround rules](schedule.svg)

All schedules, demand and economics are synthetic. These results illustrate a planning decision for a fictional carrier.

## Results

Both plans use the same 10,000 simulated evaluation days. Contribution equals fares collected minus aircraft operating costs. Unserved requests count individual flight legs.

| Minimum turn | Mean daily contribution | Mean unserved per day | Crew duties |
|---:|---:|---:|---:|
| 35 min | €173,128 | 146.0 | 8 |
| 40 min | €173,128 | 146.0 | 8 |
| 45 min | €168,465 | 264.7 | 7 |
| 50 min | €163,622 | 302.0 | 8 |
| 60 min | €163,622 | 302.0 | 8 |

**Planning implication.** For these two fixed plans, the saved duty would need to be worth roughly €4,663 per day to offset the lost contribution. A longer turn might also reduce delays. The model puts no price on that benefit. If crew costs are material, optimise duties and aircraft jointly before choosing a plan.

## Reproduce

Use Python 3.11 or 3.12 in a virtual environment. No external data or commercial solver licence is needed.

```bash
python -m pip install -r requirements.txt
python planner.py --turn 40
python planner.py --turn 45
python compare.py
python -m unittest -v
```

The planner prints each aircraft and duty assignment. The comparison script regenerates the table values and schedule.svg. Edit [rotations.csv](rotations.csv) to explore other timetables. Each row is a fixed round trip in UTC, with separate leg demand means, one fare per passenger per leg and two round-trip costs in euros. Keep rows in departure order. The tests target the supplied example.

## How it works

1. **Forecast demand.** Generate 60 historical days (seed 42) with a shared daily shock and independent leg noise, both Gaussian with standard deviations of 10 and 19 passengers respectively. Round to whole passengers and clip at zero. Compare a historical mean forecast against using all 60 days as equally weighted scenarios. Both methods select the same fleet plan at the default setting. The separate test sample (seed 43) is used only for evaluation.
2. **Assign aircraft types.** Each rotation uses one aircraft for both legs. A binary variable selects 180 seats instead of 110. Maximise total expected contribution, capping each leg's sales at its seat count before averaging over scenarios. At each departure, at most two aircraft of each type can be active. A rotation occupies an aircraft until its return plus turnaround. A chronological pass assigns actual aircraft IDs to the selected types.
3. **Pair crews.** Enumerate single and double round trips of the same type with at least 45 minutes for a crew transfer and at most ten hours from first departure to last arrival. Minimise the number of duties using a binary set partitioning model that covers each rotation exactly once. Crew may switch aircraft of the same type at the hub.
4. **Check the solution.** An independent event sweep checks every one of the 4,096 fleet assignments at 35, 45 and 50 minutes. Tests also cover aircraft conflicts, crew coverage, exact turnaround boundaries, accounting and infeasibility.

The model assumes a single day, identical aircraft within type, unlimited available crews, fixed outstation turns and no passenger connections, rebooking or cancellations. Duty rules are illustrative. This is a prototype for comparing schedules, with no operational or regulatory validation.
