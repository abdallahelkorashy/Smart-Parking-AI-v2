"""Garage grid model: cells, walls, spaces and live occupancy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

Position = Tuple[int, int]  # (row, col)


class CellType(Enum):
    WALL = "#"
    LANE = "."          # normal driving lane, cost 1
    NARROW = "n"        # narrow aisle, higher cost
    RAMP = "R"          # ramp cell: links the same (row, col) on adjacent floors, cost 4
    SPACE = "P"         # parking space
    ENTRANCE = "E"


@dataclass
class Cell:
    pos: Position
    kind: CellType
    occupied: bool = False
    blocked: bool = False  # lane blocked by an incident (dynamic)

    @property
    def step_cost(self) -> float:
        if self.kind is CellType.RAMP:
            return 4.0
        return 3.0 if self.kind is CellType.NARROW else 1.0

    @property
    def drivable(self) -> bool:
        return self.kind is not CellType.WALL and not self.blocked


class Grid:
    """The garage as a 2D grid with live occupancy."""

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.cells: Dict[Position, Cell] = {}

    @classmethod
    def from_lines(cls, lines: List[str]) -> "Grid":
        rows, cols = len(lines), max(len(l) for l in lines)
        grid = cls(rows, cols)
        for r, line in enumerate(lines):
            for c, ch in enumerate(line):
                kind = CellType(ch)
                grid.cells[(r, c)] = Cell((r, c), kind)
        return grid

    @property
    def entrance(self) -> Position:
        for p, c in self.cells.items():
            if c.kind is CellType.ENTRANCE:
                return p
        raise ValueError("map has no entrance (E)")

    def cell(self, pos: Position) -> Cell:
        return self.cells[pos]

    def neighbors(self, pos: Position, goal: Optional[Position] = None) -> List[Position]:
        """Drivable adjacent cells. A space counts only when it is the goal."""
        r, c = pos
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if nxt not in self.cells:
                continue
            cell = self.cells[nxt]
            if not cell.drivable:
                continue
            if cell.kind is CellType.SPACE and nxt != goal:
                continue  # do not cut through parking spaces
            out.append(nxt)
        return out

    def free_spaces(self) -> List[Position]:
        return [p for p, c in self.cells.items()
                if c.kind is CellType.SPACE and not c.occupied]

    def nearest_free_space(self, pos: Position) -> Optional[Position]:
        free = self.free_spaces()
        if not free:
            return None
        return min(free, key=lambda p: abs(p[0] - pos[0]) + abs(p[1] - pos[1]))

    def occupy(self, pos: Position) -> None:
        self.cells[pos].occupied = True

    def release(self, pos: Position) -> None:
        self.cells[pos].occupied = False

    def block(self, pos: Position) -> None:
        self.cells[pos].blocked = True

    def unblock(self, pos: Position) -> None:
        self.cells[pos].blocked = False
