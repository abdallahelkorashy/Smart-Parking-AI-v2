"""A* search with the Manhattan-distance heuristic. Optimal when h is admissible."""

import heapq

from ..problem import ParkingProblem
from . import SearchResult, _path_cost, _reconstruct


def search(problem: ParkingProblem) -> SearchResult:
    start = problem.initial_state
    frontier = [(problem.heuristic(start), start)]
    came_from = {start: None}
    cost_so_far = {start: 0.0}
    explored = 0
    while frontier:
        _, state = heapq.heappop(frontier)
        explored += 1
        if problem.goal_test(state):
            path = _reconstruct(came_from, start, state)
            return SearchResult(path, _path_cost(problem, path), explored)
        for action in problem.actions(state):
            nxt = problem.result(state, action)
            new_cost = cost_so_far[state] + problem.step_cost(state, action, nxt)
            if new_cost < cost_so_far.get(nxt, float("inf")):
                cost_so_far[nxt] = new_cost
                came_from[nxt] = state
                priority = new_cost + problem.heuristic(nxt)
                heapq.heappush(frontier, (priority, nxt))
    return SearchResult(None, float("inf"), explored, "no route found")
