"""Shared Problem definition: the interface every search algorithm uses."""

from __future__ import annotations

from typing import List

from .grid import Grid, Position

State = Position  # the car's current cell
ACTIONS = ("UP", "DOWN", "LEFT", "RIGHT")
DELTA = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}


class ParkingProblem:
    """Route one car from the entrance (or its current cell) to a free space."""

    def __init__(self, grid: Grid, start: State, goal: State) -> None:
        self.grid = grid
        self.initial_state = start
        self.goal = goal

    def actions(self, state: State) -> List[str]:
        out = []
        for a in ACTIONS:
            dr, dc = DELTA[a]
            nxt = (state[0] + dr, state[1] + dc)
            if nxt in self.grid.neighbors(state, goal=self.goal) or nxt == self.goal:
                out.append(a)
        return out

    def result(self, state: State, action: str) -> State:
        dr, dc = DELTA[action]
        return (state[0] + dr, state[1] + dc)

    def goal_test(self, state: State) -> bool:
        return state == self.goal

    def step_cost(self, state: State, action: str, next_state: State) -> float:
        return self.grid.cell(next_state).step_cost

    def heuristic(self, state: State) -> float:
        """Manhattan distance to the goal - used by Greedy and A*."""
        return abs(state[0] - self.goal[0]) + abs(state[1] - self.goal[1])
