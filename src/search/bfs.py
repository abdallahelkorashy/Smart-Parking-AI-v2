"""Breadth-first search (uninformed). Optimal in number of moves, not in cost."""

from collections import deque

from ..problem import ParkingProblem
from . import SearchResult, _path_cost, _reconstruct


def search(problem: ParkingProblem) -> SearchResult:
    start = problem.initial_state
    frontier = deque([start])
    came_from = {start: None}
    explored = 0
    while frontier:
        state = frontier.popleft()
        explored += 1
        if problem.goal_test(state):
            path = _reconstruct(came_from, start, state)
            return SearchResult(path, _path_cost(problem, path), explored)
        for action in problem.actions(state):
            nxt = problem.result(state, action)
            if nxt not in came_from:
                came_from[nxt] = state
                frontier.append(nxt)
    return SearchResult(None, float("inf"), explored, "no route found")
