"""How long cars stay: spots near the entrance turn over fast, far spots hold long-stay cars.

One generative model is used for (a) the simulated departures and (b) the synthetic
arrival/departure history the prediction layer learns from.
"""
from __future__ import annotations

import random
from typing import List, Tuple

from .garage import MultiGrid, space_costs


class DwellModel:
    def __init__(self, grid: MultiGrid, near: float = 14.0, far: float = 70.0) -> None:
        self.near, self.far = near, far
        costs, _, _ = space_costs(grid, grid.entrance)
        self.maxc = max(costs.values())
        self.costs = costs

    def mean(self, spot) -> float:
        x = min(1.0, self.costs.get(spot, self.maxc) / self.maxc)
        return self.near + (self.far - self.near) * x

    def sample(self, spot, rng: random.Random) -> int:
        shape = 3.0
        return int(round(4 + rng.gammavariate(shape, self.mean(spot) / shape)))


def generate_history(model: DwellModel, spots, horizon: int = 4000,
                     mean_gap: float = 8.0, seed: int = 1) -> List[Tuple[tuple, int, int]]:
    """Synthetic log of (spot, arrive_tick, depart_tick) for every spot."""
    rng = random.Random(seed)
    out = []
    for s in spots:
        t = int(rng.expovariate(1 / mean_gap))
        while t < horizon:
            d = model.sample(s, rng)
            out.append((s, t, t + d))
            t += d + 1 + int(rng.expovariate(1 / mean_gap))
    return out
