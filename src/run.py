"""Entry points for every stage. Usage: python -m src.run <stage> [options]"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics as st

from .engine import Sim, load_scenario
from .policies import AIPolicy, NaivePolicy
from .render import encode, render_side_by_side

R = "results"


def run_pair(scenario, naive_seed=0, ai=None):
    scn = load_scenario(scenario)
    a = Sim(scn, NaivePolicy(), seed=naive_seed).run()
    b = Sim(load_scenario(scenario), ai or AIPolicy(), seed=0).run()
    return a, b


def naive_seed_sweep(scenario, seeds=30, ai=None):
    ai_sim = Sim(load_scenario(scenario), ai or AIPolicy(), seed=0).run()
    rows = []
    for s in range(seeds):
        rows.append((s, Sim(load_scenario(scenario), NaivePolicy(), seed=s).run().summary()))
    return ai_sim, rows


def pct(a, b):
    return 100.0 * (a - b) / a if a else 0.0


def sbs(scenario, tag, fps=6, every=1, ai_factory=AIPolicy, titles=("Naive driver", "AI system")):
    ai_sim, rows = naive_seed_sweep(scenario, ai=ai_factory())
    a_sum = ai_sim.summary()
    # representative naive seed = the one whose avg time to park is the median over seeds
    med = sorted(rows, key=lambda r: r[1]["avg_ttp"])[len(rows) // 2][0]
    naive = Sim(load_scenario(scenario), NaivePolicy(), seed=med).run()
    n_sum = naive.summary()
    stats = dict(
        scenario=scenario, naive_seeds=len(rows), video_naive_seed=med,
        naive_mean_avg_ttp=st.mean(r[1]["avg_ttp"] for r in rows),
        naive_mean_avg_dist=st.mean(r[1]["avg_dist"] for r in rows),
        naive_mean_turns=st.mean(r[1]["turns"] for r in rows),
        naive_mean_backtracks=st.mean(r[1]["backtracks"] for r in rows),
        ai=a_sum, naive_video_run=n_sum,
        pct_less_time_mean=pct(st.mean(r[1]["avg_ttp"] for r in rows), a_sum["avg_ttp"]),
        pct_less_dist_mean=pct(st.mean(r[1]["avg_dist"] for r in rows), a_sum["avg_dist"]),
        ai_wins_time=sum(1 for r in rows if a_sum["avg_ttp"] < r[1]["avg_ttp"]),
        ai_wins_dist=sum(1 for r in rows if a_sum["avg_dist"] < r[1]["avg_dist"]),
    )
    os.makedirs(R, exist_ok=True)
    json.dump(stats, open(f"{R}/{tag}_stats.json", "w"), indent=2)
    fdir = f"{R}/frames_{tag}"
    shutil.rmtree(fdir, ignore_errors=True)
    os.makedirs(fdir)
    n = max(len(naive.history), len(ai_sim.history))
    grid = ai_sim.grid
    doors = list(ai_sim.scn.doors.values())
    idx = list(range(0, n, every)) + [n - 1]
    for k, t in enumerate(idx):
        l = naive.history[min(t, len(naive.history) - 1)]
        r = ai_sim.history[min(t, len(ai_sim.history) - 1)]
        render_side_by_side(grid, l, r, f"{fdir}/f_{k:04d}.png", titles=titles, final=(t == n - 1),
                            doors=doors or None)
    for _ in range(10):  # hold the final frame
        k += 1
        shutil.copy(f"{fdir}/f_{idx.index(n - 1) if False else len(idx) - 1:04d}.png", f"{fdir}/f_{k:04d}.png")
    encode(fdir, "f_%04d.png", f"{R}/{tag}.mp4", f"{R}/{tag}.gif", fps=fps)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("ai", "naive_video_run")}, indent=1))
    print("AI", a_sum)
    print("naive(video)", n_sum)


def algorithms(scenario, tag):
    """Same scenario, same AI system, four search algorithms behind one Problem interface."""
    out = []
    for algo in ("bfs", "ucs", "greedy", "astar"):
        sim = Sim(load_scenario(scenario), AIPolicy(algorithm=algo), seed=0).run()
        sm = sim.summary()
        sm["algorithm"] = algo
        out.append(sm)
        print(f"{algo:7s} explored={sm['cells_explored']:6d} total_dist={sm['total_dist']:7.1f} "
              f"avg_ttp={sm['avg_ttp']:.2f} plan_ms={sm['plan_ms']:.1f} replans={sm['replans']}")
    json.dump(out, open(f"{R}/algorithms_{tag}.json", "w"), indent=1)
    return out


def route_still(scenario, out):
    """Find the tick where AI routes span the most floors and save a wide still."""
    from .render import render_single
    sim = Sim(load_scenario(scenario), AIPolicy(), seed=0).run()
    best, bt = -1, 0
    for snap in sim.history:
        fl = set()
        for cid, pos, state, path, pre in snap["cars"]:
            if state == "driving":
                fl |= {p[0] for p in path}
        score = len(fl) * 100 + sum(1 for c in snap["cars"] if c[2] == "driving" and len({p[0] for p in c[3]}) > 1)
        if score > best:
            best, bt = score, snap["t"]
    render_single(sim.grid, sim.history[bt], out)
    floors_used = {}
    for c in sim.cars:
        floors_used[c.spot[0]] = floors_used.get(c.spot[0], 0) + 1
    print("route still at tick", bt, "cars parked per floor:", floors_used)
    return floors_used


def fit_predictor(grid, seed=99, horizon=4000, dwell=(14, 70)):
    from .dwell import DwellModel, generate_history
    from .predict import FreeSoonModel
    model = DwellModel(grid, *dwell)
    hist = generate_history(model, grid.spaces(), horizon, seed=seed)
    return FreeSoonModel(hist), model


def predict_stage(n_scen=100, n_ticks=15):
    import random
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .dwell import generate_history
    from .scenario_gen import random_busy
    grid = random_busy(0).build()
    pred, dmodel = fit_predictor(grid)
    # 1) calibration on a held-out history (different seed)
    held = generate_history(dmodel, grid.spaces(), 4000, seed=12345)
    rng = random.Random(0)
    bins = [[0, 0] for _ in range(10)]
    # sample "a random moment while a spot is occupied": stays are picked in proportion to length
    stays = rng.choices(held, weights=[d - a for _, a, d in held], k=40000)
    for spot, a, d in stays:
        age = rng.uniform(0, d - a - 1)
        p = pred.p_free(spot, age, n_ticks)
        b = min(9, int(p * 10))
        bins[b][0] += 1
        bins[b][1] += (d - a) <= age + n_ticks
    # 2) policy comparison: pure-nearest vs nearest+prediction over random crowded garages
    wins = losses = ties = 0
    used_w = used_l = used_t = 0
    a_all, b_all, diffs = [], [], []
    for seed in range(n_scen):
        a = Sim(random_busy(seed), AIPolicy(), seed=0).run()
        b = Sim(random_busy(seed), AIPolicy(predictor=pred, name="ai+pred"), seed=0).run()
        x, y = a.summary()["avg_ttp"], b.summary()["avg_ttp"]
        a_all.append(x), b_all.append(y), diffs.append(x - y)
        used = b.stats.soon_picks > 0
        if y < x - 1e-9:
            wins += 1; used_w += used
        elif y > x + 1e-9:
            losses += 1; used_l += used
        else:
            ties += 1; used_t += used
    used_n = used_w + used_l + used_t
    res = dict(scenarios=n_scen, horizon_ticks=n_ticks, wins=wins, losses=losses, ties=ties,
               scenarios_where_prediction_changed_a_choice=used_n,
               wins_among_those=used_w, losses_among_those=used_l, ties_among_those=used_t,
               mean_avg_ttp_nearest=st.mean(a_all), mean_avg_ttp_predict=st.mean(b_all),
               mean_gain_ticks=st.mean(diffs),
               pct_gain=pct(st.mean(a_all), st.mean(b_all)),
               calibration=[dict(bin=f"{i/10:.1f}-{(i+1)/10:.1f}", n=n, observed=(k / n if n else None)) for i, (n, k) in enumerate(bins)],
               history_stays=len(pred.glob))
    json.dump(res, open(f"{R}/prediction_stats.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    xs = [i / 10 + 0.05 for i in range(10) if bins[i][0]]
    ys = [bins[i][1] / bins[i][0] for i in range(10) if bins[i][0]]
    ax[0].plot([0, 1], [0, 1], "--", color="#999"); ax[0].plot(xs, ys, "o-", color="#1b7f3b")
    ax[0].set_title(f"Calibration (held-out history)\npredicted vs observed P(free within {n_ticks} ticks)", fontsize=10)
    ax[0].set_xlabel("predicted"); ax[0].set_ylabel("observed")
    ax[1].bar(["prediction\nbetter", "tie", "nearest\nbetter"], [wins, ties, losses], color=["#2a9d8f", "#adb5bd", "#e76f51"])
    ax[1].set_title(f"Avg time to park, {n_scen} random crowded garages", fontsize=10)
    ax[2].bar(["pure nearest", "nearest +\nprediction"], [st.mean(a_all), st.mean(b_all)], color=["#4361ee", "#2a9d8f"])
    ax[2].set_title("Mean avg time to park (ticks)", fontsize=10)
    for a_ in ax[1:]:
        for pch in a_.patches:
            a_.annotate(f"{pch.get_height():.1f}" if a_ is ax[2] else f"{int(pch.get_height())}", (pch.get_x() + pch.get_width() / 2, pch.get_height()), ha="center", va="bottom")
    fig.tight_layout(); fig.savefig(f"{R}/prediction.png", dpi=110); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k != "calibration"}, indent=1))
    for c in res["calibration"]:
        print(c)
    return res


def ga_stage(scenario="scenarios/garage_05_ga_batches.txt", n_batches=30):
    import random
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .ga import components, cost, greedy_nearest, make_instance, run_ga
    scn = load_scenario(scenario)
    grid = scn.build()
    spaces = grid.spaces()
    rng = random.Random(7)
    curves_b, curves_a, gains, rows = [], [], [], []
    for b in range(n_batches):
        free = rng.sample(spaces, 45)
        doors = [scn.doors[rng.choice(list(scn.doors))] for _ in range(8)]
        inst = make_instance(grid, free, doors)
        res = run_ga(inst, seed=b)
        gr = greedy_nearest(inst)
        curves_b.append(res.history_best); curves_a.append(res.history_avg)
        rows.append(dict(ga=res.best_cost, greedy=cost(inst, gr), ga_parts=components(inst, res.genes),
                         greedy_parts=components(inst, gr)))
    gens = len(curves_b[0])
    mean_b = [st.mean(c[g] for c in curves_b) for g in range(gens)]
    mean_a = [st.mean(c[g] for c in curves_a) for g in range(gens)]
    # full simulation: naive vs AI nearest vs AI + GA on the batch scenario
    ga_sim = Sim(load_scenario(scenario), AIPolicy(ga=True, name="ai+ga"), seed=0).run()
    ai_sim = Sim(load_scenario(scenario), AIPolicy(), seed=0).run()
    nv = [Sim(load_scenario(scenario), NaivePolicy(), seed=s).run().summary() for s in range(30)]
    keys = ("avg_ttp", "avg_dist", "avg_walk")
    sims = {"naive (mean of 30 seeds)": {k: st.mean(x[k] for x in nv) for k in keys},
            "ai nearest": {k: ai_sim.summary()[k] for k in keys},
            "ai + GA": {k: ga_sim.summary()[k] for k in keys}}
    comp = lambda key, i: st.mean(r[key][i] for r in rows)
    res = dict(batches=n_batches, cars_per_batch=8, candidate_spaces=45, generations=gens,
               mean_cost_greedy=st.mean(r["greedy"] for r in rows), mean_cost_ga=st.mean(r["ga"] for r in rows),
               pct_better=pct(st.mean(r["greedy"] for r in rows), st.mean(r["ga"] for r in rows)),
               ga_beats_greedy=sum(1 for r in rows if r["ga"] < r["greedy"] - 1e-9),
               parts_greedy=dict(drive=comp("greedy_parts", 0), congestion=comp("greedy_parts", 1), walk=comp("greedy_parts", 2)),
               parts_ga=dict(drive=comp("ga_parts", 0), congestion=comp("ga_parts", 1), walk=comp("ga_parts", 2)),
               first_gen_best_fitness=mean_b[0], last_gen_best_fitness=mean_b[-1],
               simulation=sims, sim_batches=[dict(tick=g["tick"], cars=g["cars"], ga_cost=g["ga_cost"], greedy_cost=g["greedy_cost"]) for g in ga_sim.ga_log])
    json.dump(res, open(f"{R}/ga_stats.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    x = range(1, gens + 1)
    for c in curves_b:
        ax[0].plot(x, c, color="#2a9d8f", alpha=0.12)
    ax[0].plot(x, mean_b, color="#1b7f3b", lw=2.5, label="best fitness (mean of 30 batches)")
    ax[0].plot(x, mean_a, color="#e76f51", lw=2.5, label="average fitness (mean of 30 batches)")
    ax[0].axhline(-res["mean_cost_greedy"], color="#4361ee", ls="--", label="nearest-first baseline")
    ax[0].set_xlabel("generation"); ax[0].set_ylabel("fitness = - (drive + 1.5 congestion + 1.5 walk)")
    ax[0].set_title("GA fitness per generation (8 cars, 45 candidate spaces)", fontsize=10); ax[0].legend(fontsize=8, loc="lower right")
    g0 = ga_sim.ga_log[0]
    ax[1].plot(range(1, len(g0["best"]) + 1), g0["best"], color="#1b7f3b", lw=2.5, label="best")
    ax[1].plot(range(1, len(g0["avg"]) + 1), g0["avg"], color="#e76f51", lw=2.5, label="average")
    ax[1].axhline(-g0["greedy_cost"], color="#4361ee", ls="--", label="nearest-first")
    ax[1].set_title(f"First arriving batch in the simulation (tick {g0['tick']}, {g0['cars']} cars)", fontsize=10)
    ax[1].set_xlabel("generation"); ax[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{R}/ga_fitness.png", dpi=110); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items()}, indent=1))
    return res


def dashboard(scenario="scenarios/garage_05_ga_batches.txt", out="results/dashboard.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    scn = load_scenario(scenario)
    grid = scn.build()
    pred, _ = fit_predictor(grid, dwell=scn.dwell)
    mk = {"AI (A*, nearest)": lambda: AIPolicy(), "AI + prediction": lambda: AIPolicy(predictor=pred, name="p"),
          "AI + GA": lambda: AIPolicy(ga=True, name="g"), "AI + prediction + GA": lambda: AIPolicy(predictor=pred, ga=True, name="pg")}
    sims = {k: Sim(load_scenario(scenario), f(), seed=0).run() for k, f in mk.items()}
    nv = [Sim(load_scenario(scenario), NaivePolicy(), seed=s).run() for s in range(30)]
    n_sum = [x.summary() for x in nv]
    n_spaces = len(grid.spaces())
    cols = {"Naive driver": "#c1121f", "AI (A*, nearest)": "#4361ee", "AI + prediction": "#7209b7",
            "AI + GA": "#f4a261", "AI + prediction + GA": "#1b7f3b"}
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    # 1 occupancy over time
    T = max(len(s.occupancy) for s in list(sims.values()) + nv)
    pad = lambda o: o + [o[-1]] * (T - len(o))
    mean_n = [st.mean(pad(x.occupancy)[t] for x in nv) / n_spaces * 100 for t in range(T)]
    ax[0, 0].plot(mean_n, color=cols["Naive driver"], lw=2, label="Naive (mean of 30 seeds)")
    for k, sm in sims.items():
        ax[0, 0].plot([v / n_spaces * 100 for v in pad(sm.occupancy)], color=cols[k], lw=1.8, label=k)
    ax[0, 0].set_title("Garage occupancy over time"); ax[0, 0].set_xlabel("tick"); ax[0, 0].set_ylabel("% of spaces occupied")
    ax[0, 0].legend(fontsize=7)
    # 2 average time to park
    names = ["Naive driver"] + list(sims)
    vals = [st.mean(x["avg_ttp"] for x in n_sum)] + [s.summary()["avg_ttp"] for s in sims.values()]
    errs = [st.pstdev([x["avg_ttp"] for x in n_sum])] + [0] * len(sims)
    b = ax[0, 1].bar(range(len(names)), vals, yerr=errs, color=[cols[n] for n in names], capsize=4)
    ax[0, 1].set_xticks(range(len(names))); ax[0, 1].set_xticklabels([n.replace(" + ", "\n+ ").replace(" (", "\n(") for n in names], fontsize=7)
    ax[0, 1].bar_label(b, fmt="%.1f"); ax[0, 1].set_title("Average time to park (ticks, lower is better)")
    # 3 distance, turns, backtracks
    dist = [st.mean(x["avg_dist"] for x in n_sum)] + [s.summary()["avg_dist"] for s in sims.values()]
    b = ax[0, 2].bar(range(len(names)), dist, color=[cols[n] for n in names])
    ax[0, 2].set_xticks(range(len(names))); ax[0, 2].set_xticklabels([n.replace(" + ", "\n+ ").replace(" (", "\n(") for n in names], fontsize=7)
    ax[0, 2].bar_label(b, fmt="%.1f"); ax[0, 2].set_title("Average distance driven per car (cost units)")
    # 4 algorithm comparison (explored cells)
    algs = json.load(open(f"{R}/algorithms_multifloor.json"))
    b = ax[1, 0].bar([a["algorithm"] for a in algs], [a["cells_explored"] for a in algs], color=["#4361ee", "#7209b7", "#f72585", "#2a9d8f"])
    ax[1, 0].bar_label(b, fmt="%d")
    ax[1, 0].set_title("Search algorithms: cells explored (3-floor garage)\ntotal driven cost: " + ", ".join(f"{a['algorithm']} {a['total_dist']:.0f}" for a in algs), fontsize=9)
    # 5 prediction
    ps = json.load(open(f"{R}/prediction_stats.json"))
    b = ax[1, 1].bar(["prediction\nbetter", "tie", "pure nearest\nbetter"], [ps["wins"], ps["ties"], ps["losses"]], color=["#2a9d8f", "#adb5bd", "#e76f51"])
    ax[1, 1].bar_label(b); ax[1, 1].set_title(f"Prediction vs pure-nearest, {ps['scenarios']} random crowded garages\n(avg time to park {ps['mean_avg_ttp_nearest']:.2f} -> {ps['mean_avg_ttp_predict']:.2f} ticks)", fontsize=9)
    # 6 GA curve
    gs = json.load(open(f"{R}/ga_stats.json"))
    g0 = sims["AI + GA"].ga_log[0]
    ax[1, 2].plot(g0["best"], color="#1b7f3b", lw=2.5, label="best fitness"); ax[1, 2].plot(g0["avg"], color="#e76f51", lw=2.5, label="average fitness")
    ax[1, 2].axhline(-g0["greedy_cost"], color="#4361ee", ls="--", label="nearest-first")
    ax[1, 2].set_ylim(-g0["greedy_cost"] * 2.2, -g0["ga_cost"] * 0.8)
    ax[1, 2].set_title("GA fitness per generation (first batch of 8 cars)", fontsize=10); ax[1, 2].set_xlabel("generation"); ax[1, 2].legend(fontsize=8)
    fig.suptitle("Smart Parking AI - results dashboard (3 floors, 24 cars in 3 waves, scenario garage_05)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(out, dpi=100); plt.close(fig)
    tab = {n: dict(avg_ttp=v, avg_dist=d) for n, v, d in zip(names, vals, dist)}
    for k, s_ in sims.items():
        tab[k]["avg_walk"] = s_.summary()["avg_walk"]; tab[k]["turns"] = s_.summary()["turns"]; tab[k]["backtracks"] = s_.summary()["backtracks"]
    tab["Naive driver"]["avg_walk"] = st.mean(x["avg_walk"] for x in n_sum)
    tab["Naive driver"]["turns"] = st.mean(x["turns"] for x in n_sum); tab["Naive driver"]["backtracks"] = st.mean(x["backtracks"] for x in n_sum)
    json.dump(tab, open(f"{R}/dashboard_table.json", "w"), indent=1)
    print(json.dumps(tab, indent=1))


def robustness(n_garages=30, n_naive=5):
    """Naive vs AI over many random garages (not only the one shown in the video)."""
    from .scenario_gen import random_static
    rows = []
    for g in range(n_garages):
        ai = Sim(random_static(g), AIPolicy(), seed=0).run().summary()
        nv = [Sim(random_static(g), NaivePolicy(), seed=s).run().summary() for s in range(n_naive)]
        rows.append(dict(garage=g, ai_ttp=ai["avg_ttp"], ai_dist=ai["avg_dist"],
                         naive_ttp=st.mean(x["avg_ttp"] for x in nv), naive_dist=st.mean(x["avg_dist"] for x in nv),
                         naive_back=st.mean(x["backtracks"] for x in nv), ai_back=ai["backtracks"]))
    res = dict(garages=n_garages, naive_seeds_each=n_naive,
               pct_less_time=pct(st.mean(r["naive_ttp"] for r in rows), st.mean(r["ai_ttp"] for r in rows)),
               pct_less_dist=pct(st.mean(r["naive_dist"] for r in rows), st.mean(r["ai_dist"] for r in rows)),
               ai_better_time_in=sum(1 for r in rows if r["ai_ttp"] < r["naive_ttp"]),
               ai_better_dist_in=sum(1 for r in rows if r["ai_dist"] < r["naive_dist"]),
               per_garage_pct_time_min=min(pct(r["naive_ttp"], r["ai_ttp"]) for r in rows),
               per_garage_pct_time_max=max(pct(r["naive_ttp"], r["ai_ttp"]) for r in rows),
               mean_naive_backtracks=st.mean(r["naive_back"] for r in rows), mean_ai_backtracks=st.mean(r["ai_back"] for r in rows))
    json.dump(res, open(f"{R}/robustness_stats.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sbs", "algos", "still", "predict", "ga", "dashboard", "robust"])
    ap.add_argument("--scenario", default="scenarios/garage_02_busy.txt")
    ap.add_argument("--tag", default="sidebyside")
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--ai", choices=["plain", "pred", "ga", "full"], default="plain")
    a = ap.parse_args()
    if a.stage == "sbs":
        factory = AIPolicy
        if a.ai in ("pred", "full"):
            scn0 = load_scenario(a.scenario)
            pred, _ = fit_predictor(scn0.build(), dwell=scn0.dwell or (14, 70))
            factory = lambda: AIPolicy(predictor=pred, ga=(a.ai == "full"), name="ai+pred")
        elif a.ai == "ga":
            factory = lambda: AIPolicy(ga=True, name="ai+ga")
        sbs(a.scenario, a.tag, a.fps, ai_factory=factory)
    elif a.stage == "algos":
        algorithms(a.scenario, a.tag)
    elif a.stage == "robust":
        robustness()
    elif a.stage == "dashboard":
        dashboard()
    elif a.stage == "ga":
        ga_stage()
    elif a.stage == "predict":
        predict_stage()
    elif a.stage == "still":
        route_still(a.scenario, f"{R}/{a.tag}.png")


if __name__ == "__main__":
    main()
