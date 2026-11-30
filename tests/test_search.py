"""Run: python -m tests.test_search   (no pytest needed)"""
from src.engine import load_scenario
from src.garage import MultiProblem, space_costs
from src.search import astar, bfs, greedy, ucs


def main():
    scn = load_scenario("scenarios/garage_03_multifloor.txt")
    g = scn.build()
    costs, _, _ = space_costs(g, g.entrance)
    n = bad = 0
    for s in list(costs)[::7]:
        r = {m.__name__.split(".")[-1]: m.search(MultiProblem(g, g.entrance, s)) for m in (bfs, ucs, greedy, astar)}
        n += 1
        assert abs(r["ucs"].path_cost - costs[s]) < 1e-9, (s, r["ucs"].path_cost, costs[s])
        assert abs(r["astar"].path_cost - costs[s]) < 1e-9, "A* must be optimal across floors"
        assert r["greedy"].path_cost >= costs[s] - 1e-9 and r["bfs"].path_cost >= costs[s] - 1e-9
        bad += r["astar"].cells_explored > r["ucs"].cells_explored
    floors = {s[0] for s in costs}
    print(f"ok: {n} targets on floors {sorted(floors)}; UCS and A* match Dijkstra cost; A* explored more than UCS on {bad}")


if __name__ == "__main__":
    main()
