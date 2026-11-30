"""One module per search algorithm, all sharing the ParkingProblem interface."""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from ..problem import ParkingProblem, State


@dataclass
class SearchResult:
    path: Optional[List[State]]   # cells from start (inclusive) to goal, or None
    path_cost: float
    cells_explored: int
    notes: str = field(default="")


def _reconstruct(came_from: Dict[State, State], start: State, goal: State) -> List[State]:
    node = goal
    path = [node]
    while node != start:
        node = came_from[node]
        path.append(node)
    path.reverse()
    return path


def _path_cost(problem: ParkingProblem, path: List[State]) -> float:
    cost = 0.0
    for a, b in zip(path, path[1:]):
        cost += problem.grid.cell(b).step_cost
    return cost
