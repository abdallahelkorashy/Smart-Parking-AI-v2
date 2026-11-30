"""Uniform-cost search (uninformed, cost-aware). Optimal in path cost."""

import heapq

from ..problem import ParkingProblem
from . import SearchResult, _path_cost, _reconstruct


def search(problem: ParkingProblem) -> SearchResult:
    start = problem.initial_state
    frontier = [(0.0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0.0}
    explored = 0
    while frontier:
        cost, state = heapq.heappop(frontier)
        if cost > cost_so_far.get(state, float("inf")):
            continue  # stale heap entry
        explored += 1
        if problem.goal_test(state):
            path = _reconstruct(came_from, start, state)
            return SearchResult(path, _path_cost(problem, path), explored)
        for action in problem.actions(state):
            nxt = problem.result(state, action)
            new_cost = cost + problem.step_cost(state, action, nxt)
            if new_cost < cost_so_far.get(nxt, float("inf")):
                cost_so_far[nxt] = new_cost
                came_from[nxt] = state
                heapq.heappush(frontier, (new_cost, nxt))
    return SearchResult(None, float("inf"), explored, "no route found")
