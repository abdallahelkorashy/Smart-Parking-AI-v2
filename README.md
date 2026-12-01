# Smart Parking AI (v2)

> v2 builds on the submitted version (kept unchanged in `src/simulate.py`, `scenarios/garage_01.txt`). New: naive-vs-AI side-by-side run, multi-floor garage with ramps, a prediction layer, a genetic-algorithm allocator, a dashboard and slide-ready video. Every number below comes from `./make_all.sh`. All plots and videos in `results/` come from that script and are committed to this repository.

**CS313 - Artificial Intelligence - Course Project** (simulation-based, 4 weeks)

A simulated smart-garage guidance system: instead of drivers circling the lanes
looking for a free space, the system assigns a space to every entering car and
guides it there by the shortest route, re-routing live as the garage changes.

## Team (7 members)

| # | Member | Role |
|---|--------|------|
| 1 | Abdallah Mohammed Elsayed Elkorashy | Team lead: integration, repo, final report |
| 2 | Muhammed Saleh Fetouh Elsayad | Problem formulation and garage model (grid, states, PEAS) |
| 3 | Omar Elbakry Yehia Elbakry | Uninformed search (BFS, UCS) |
| 4 | Omar Abdelaziem Mohammed Soliman | Informed search (Greedy, A*) and the heuristic |
| 5 | Mazen Nabil Mohammed Elrasi | Simulation and visualization (animation, live metrics panel) |
| 6 | Eslam Gamal Elbana | Live re-routing and multi-car coordination |
| 7 | Ziad Amir Mohammed Reda | Metrics, comparison plots and the GA layer |

## 1. Problem and today's natural logic

Drivers entering a multi-aisle parking garage circle the lanes looking for a
free space. The natural logic is pure trial and error: drive forward, look left
and right, turn when an aisle looks promising, backtrack when it is full. This
wastes time and fuel, adds congestion inside the garage, and produces queues at
the entrance. A driver has no information about space availability beyond what
he can see, and no plan beyond the next turn.

## 2. Proposed solution

The garage is modeled as a **grid** (driving lanes, walls, ramps, free and
occupied spaces). Several cars are active **at the same time**. For every car
entering, the system:

1. assigns a target space (nearest, or chosen by a smarter allocation layer),
2. computes the route from the entrance to that space with a search algorithm,
3. **re-routes live** when the lot changes while a car is moving - another car
   takes the target space, an aisle becomes blocked, or a better space opens.

The output is a visual grid simulation: cars move, arrows show assigned routes,
and a side panel reports metrics live.

## 3. Where the AI is

- **Search as the core.** Route finding is an explicit uninformed vs. informed
  search problem: **BFS**, **UCS**, **Greedy best-first**, and **A\*** with a
  Manhattan-distance heuristic over the garage grid.
- **Measured comparison, not a demo.** The four algorithms run on the same
  scenarios and are compared on **cells explored**, **path cost** and
  **re-planning time** when re-routing happens. Results go into a comparison
  table and plots.
- **Optional genetic-algorithm layer.** Space assignment (or a static layout)
  is optimized by a **genetic algorithm**: chromosomes map cars to spaces;
  fitness penalizes walking distance, driving distance and congestion;
  selection, crossover and mutation improve the assignment over generations.

## 4. Problem formulation

- **Initial state:** car at the entrance cell (row, col), with the current
  occupancy map.
- **Actions:** move Up / Down / Left / Right into a drivable cell.
- **Transition model:** move to the adjacent cell; walls, parked cars and other
  moving cars are blocked.
- **Goal test:** the current cell is a free parking space assigned to this car.
- **Path cost:** 1 per normal cell; higher cost for narrow aisles or ramps, so
  cheaper routes are preferred.

## 5. PEAS and environment type

| | |
|---|---|
| **Performance** | Minimized time and distance to a free space; fewer conflicts and re-routes |
| **Environment** | The garage: spaces, lanes, walls, other cars |
| **Actuators** | On-screen guidance (arrows / highlighted route) per car |
| **Sensors** | Simulated occupancy sensors (per-cell free/occupied), the role cameras play in a real garage |

The environment is **partially observable** (availability is known only where
sensors report), **multi-agent** (several cars), **dynamic** (it changes while
a car plans and moves), **discrete** and **sequential**.

## 6. What is new (not a re-run of last year's 8-puzzle)

- **A real problem with a stated benefit** - less circling, less fuel, less
  congestion - not an abstract puzzle.
- **A system, not a static benchmark:** multiple concurrent cars and a **live
  re-routing loop** on a garage that changes during execution.
- **Metrics-first:** the same scenarios across algorithms, with a comparison
  table and plots, so conclusions are measured, not asserted.
- **An optional GA layer** that goes beyond the search sections and uses the
  Genetic Algorithms material.

## 7. Four-week plan

| Week | Goal | Output | Lead members |
|------|------|--------|--------------|
| 1 | Garage model + problem formulation | Grid representation, scenario generator, shared `Problem` class, proposal | #2, #1 |
| 2 | Search algorithms + visual simulation | BFS/UCS/Greedy/A* working; animated grid with moving cars and route arrows | #3, #4, #5 |
| 3 | Dynamic re-routing + metrics | Live re-planning on lot changes; metrics logging; comparison table and plots | #6, #7 |
| 4 | GA layer (optional) + packaging | Genetic assignment experiment; report; presentation rehearsal and slides | #7, #1, all |

## 8. Repository structure

```
Smart-Parking-AI-v2/
|- src/
|  |- grid.py            # garage grid, cells, occupancy (+ ramp cell, cost 4)
|  |- garage.py          # multi-floor grid (floor,row,col), MultiProblem, Dijkstra helpers
|  |- problem.py         # state, actions, goal test, path cost (shared by all search algorithms)
|  |- search/            # bfs.py ucs.py greedy.py astar.py - unchanged, now also route across floors
|  |- engine.py          # scenario loader + tick simulation, one history per policy
|  |- policies.py        # NaivePolicy (human baseline) and AIPolicy (search + assignment + live re-plan)
|  |- dwell.py predict.py# dwell-time model, synthetic history, "free soon" probability
|  |- ga.py              # genetic-algorithm batch allocation
|  |- render.py          # side-by-side frames, metrics strip, ffmpeg packaging
|  |- run.py             # all stages: sbs, still, algos, predict, robust, ga, dashboard
|  |- scenario_gen.py    # writes scenarios/*.txt (seeded)
|  `- simulate.py        # original single-floor simulation from the first version
|- scenarios/            # garage_01 (original) + garage_02..05 (new)
|- tests/test_search.py  # A* and UCS match Dijkstra across floors
|- results/              # json stats, plots, mp4 and gif (all committed)
|- make_all.sh           # regenerates everything in results/
|- Smart_Parking_AI_Proposal.pdf  # two-page proposal
`- README.md
```

## 9. How to run

Python 3.9+, matplotlib (`pip install matplotlib`), ffmpeg only for mp4/gif. Everything else is the standard library.

```bash
python -m src.simulate --scenario scenarios/garage_01.txt --compare   # original version, unchanged
python -m tests.test_search                                           # search correctness across floors
python -m src.run sbs --scenario scenarios/garage_02_busy.txt --tag sidebyside      # naive vs AI video
python -m src.run sbs --scenario scenarios/garage_03_multifloor.txt --tag multifloor_sbs
python -m src.run predict      # prediction layer: calibration + win rate vs pure nearest
python -m src.run robust       # naive vs AI over 30 random garages
python -m src.run ga           # GA fitness curves and GA vs nearest-first
python -m src.run dashboard    # results/dashboard.png
./make_all.sh                  # everything, ~4 minutes
```

Scenario files: floor maps (`floor N` then ASCII rows: `#` wall, `.` lane, `n` narrow, `P` space, `E` entrance,
`R` ramp linking the same row/col on adjacent floors), then `spawn <tick> <door>`, `pre <floor> <row> <col> <leave_tick> <parked_at>`
(a car already parked), `door <id> <floor> <row> <col>` (a car's destination), `dwell <near> <far>` and
`event <tick> take|block|unblock <floor> <row> <col>`. The original `garage_01.txt` format still loads.

## 10. What was added and what it measured

Time is in simulation ticks (one lane cell = 1 tick, a ramp cell = 4). "Distance" is path cost driven.
All runs use the same map, arrival schedule, pre-parked cars and incidents for both sides.

### 10.1 Naive driver vs AI system (side by side)

**Baseline (`NaivePolicy`).** No map and no global search. It sees free spaces only within 2 cells, drives to the nearest one it sees,
otherwise keeps driving (straight first, unvisited cells first) and turns around at dead ends or full aisles. It is random-tie-broken,
so every figure for it is a mean over 30 random seeds; the video uses the seed whose time to park is the median.
**AI system.** Picks the cheapest free space by true route cost, reserves it, routes with A*, re-plans when the target is taken or the aisle is blocked.

| Scenario | Naive avg time to park | AI avg time to park | Less time | Less distance | AI better than naive in |
|---|---:|---:|---:|---:|---|
| `garage_02_busy` (1 floor, 20 cars) | 66.2 | 22.6 | 66% | 66% | 30/30 seeds |
| `garage_03_multifloor` (3 floors, 24 cars) | 76.4 | 49.1 | 36% | 35% | 30/30 seeds |
| `garage_05_ga_batches` (3 floors, 24 cars, departures) | 33.7 | 31.4 | 7% | 12% | 27/30 time, 30/30 distance |
| 30 random single-floor garages (`robust`) | | | **31%** | **44%** | 29/30 garages time, 30/30 distance |

Backtracks (U-turns): naive 28 / 31 / 19 per run on the first three rows and 14 on average in the random garages; the AI makes 0 (1 in one dispatch).
Turns (AI vs naive mean): garage_02 52 vs 88, garage_03 91 vs 136, garage_05 67 vs 70, so the turn gap is smaller than the distance gap on the last one.
The saving depends on how full the garage is: it is large when free spaces are far away and the naive driver has to hunt,
and small in `garage_05` where free spaces are plentiful. In one of the 30 random garages the AI was 12% slower than naive (see `results/robustness_stats.json`).

Media in `results/`: `results/sidebyside.mp4` / `.gif`, `results/multifloor_sbs.mp4` / `.gif`. Each has a live metrics strip under each panel
(time to park per car, distance, turns, backtracks, running totals) and the final summary line.

### 10.2 Multi-floor garage

Floors are separate grids joined by ramp cells (cost 4 per step), and the search code is unchanged: `MultiProblem` only changes
`actions`/`heuristic` (Manhattan plus 4 per floor, admissible). `python -m tests.test_search` checks that UCS and A* costs equal an
independent Dijkstra for 33 targets across 3 floors. On `garage_03_multifloor`, with the ground floor full, the AI parked 12 cars on floor 1 and 12 on floor 2 (`results/multifloor_route.png` shows routes crossing ramps).

| Algorithm (3-floor garage, 24 cars) | Cells explored | Total driven cost |
|---|---:|---:|
| BFS | 3200 | 1209 |
| UCS | 3398 | 1203 |
| Greedy | 1985 | 1292 |
| A* | 2536 | 1203 |

A* matches UCS's optimal cost with about 25% fewer cells; Greedy explores least but drives 7% farther; BFS ignores ramp cost.
Single-floor `garage_02_busy`: BFS 1793 / UCS 1812 / Greedy 684 / A* 1072 cells, cost 472 / 472 / 520 / 472.

### 10.3 Prediction layer

`src/predict.py` learns, per space, how long cars stay from a synthetic history of arrivals and departures (23,136 stays; spaces near the entrance
turn over faster than far ones). For an occupied space with age `a` it estimates P(frees within N ticks | occupied for `a`), smoothed with the garage-wide distribution.
The AI compares a free but far space with an occupied nearer one that will probably free by the time the car arrives, and waits up to 8 ticks beside it.
The locally generated prediction video uses a heat overlay (orange tint on occupied spaces, stronger = more likely to free within 15 ticks).

- Calibration on a held-out history is close to the diagonal (e.g. predicted 0.3-0.4 vs observed 0.35, 0.5-0.6 vs 0.51; the locally generated calibration plot).
- Over 100 random crowded garages with a burst of arrivals, prediction beat pure-nearest on average time to park in **50**, tied in 46, lost in 4.
  Mean time to park 5.05 -> 4.45 ticks (12% lower). It changed a decision in 55 of the 100; it won 50 of those.
- Caveat: the history and the test garages come from the same dwell model, so this measures the layer, not real-world accuracy.
  Gains are small in absolute ticks because the model has near-entrance spots turning over quickly.
- On `garage_05` it lowered the AI's average distance from 24.8 to 19.7 with time 30.7 -> 30.5, but see the GA note below.

### 10.4 Genetic algorithm allocation

`src/ga.py`: a chromosome gives each car in a batch a distinct space; fitness is -(driving distance + 1.5 x congestion + 1.5 x walking distance to the car's destination),
with tournament selection, distinctness-preserving crossover, swap/re-pick mutation and elitism. The population starts random (the nearest-first answer is not injected).
The locally generated fitness plot shows best and average fitness per generation.

Over 30 random batches (8 cars, 45 free spaces, 3 floors) the GA beat nearest-first assignment in 30/30, with total cost 343 -> 297 (13% lower):
driving +4.5, congestion -12.7, walking -21.
In the simulation (`garage_05`) it cut average walking distance from 14.0 (nearest) to 9.4 and cost 0.75 ticks of time to park (30.7 -> 31.4).
So it trades a little driving for less walking and less aisle sharing, as the fitness asks. When the GA handles a batch it only assigns free spaces,
so "AI + prediction + GA" equals "AI + GA" on this scenario.

### 10.5 Dashboard

The locally generated dashboard plots occupancy over time, average time to park, distance, algorithm comparison, prediction wins, and the GA curve.
Slide video: `results/showcase.mp4` (3 floors, three waves, GA allocation, destination stars; 6% less time, 13% less distance in that run). The side-by-side video is clearest for a first slide. Summary stats per run are written to `results/*_stats.json`.

### 10.6 Original single-floor result (unchanged)

`python -m src.simulate --scenario scenarios/garage_01.txt --compare` still gives the same table as in the submitted version:
BFS 112 / UCS 115 / Greedy 63 / A* 69 cells explored, driven cost 27 for all four.

### 10.7 Limits

- Simulation only: cars move one cell per tick; ramps and narrow aisles cost more time through a cool-down; departing cars vanish from their space.
- The naive baseline is our model of a human driver, not measured behaviour. The numbers move with its vision radius (2 cells).
- Each garage has one AI run (the AI is deterministic); the naive side is averaged over seeds.
- Prediction and GA gains are measured on generated data and generated garages.

## 11. Visual results

All of the files below are committed in `results/` and are regenerated by `./make_all.sh`.

Side-by-side, the naive driver (left) against the AI system (right), same map and same arrivals:

![side by side](results/sidebyside.gif)

The same comparison on the three-floor garage, where the AI crosses ramps and the naive driver does not:

![multi-floor side by side](results/multifloor_sbs.gif)

With the prediction layer choosing spaces that will be free soon instead of the nearest one:

![prediction side by side](results/prediction_sbs.gif)

The dashboard of a run, and the routes the AI planned across floors:

![dashboard](results/dashboard.png)

![multi-floor routes](results/multifloor_route.png)

The GA fitness curve, the prediction calibration and the algorithm comparison:

![GA fitness](results/ga_fitness.png)

![prediction](results/prediction.png)

![algorithm comparison](results/comparison.png)

Full-quality videos: [sidebyside.mp4](results/sidebyside.mp4), [multifloor_sbs.mp4](results/multifloor_sbs.mp4), [prediction_sbs.mp4](results/prediction_sbs.mp4), [showcase.mp4](results/showcase.mp4).
