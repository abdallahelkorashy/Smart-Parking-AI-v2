"""Prediction layer: P(spot frees within the next N ticks), learned from a history log.

For each spot we keep the dwell durations seen in the history. Given that the spot has
already been occupied for `age` ticks, the empirical conditional probability is

    P(free within N | occupied for age) = #(age < d <= age + N) / #(d > age)

smoothed with the garage-wide dwell distribution (prior weight `w`) so spots with little
history are not over-trusted.
"""
from __future__ import annotations

import bisect
from collections import defaultdict
from typing import Dict, List


class FreeSoonModel:
    def __init__(self, history, prior_weight: float = 6.0) -> None:
        self.w = prior_weight
        per: Dict[tuple, List[int]] = defaultdict(list)
        for spot, a, d in history:
            per[spot].append(d - a)
        self.per = {s: sorted(v) for s, v in per.items()}
        self.glob = sorted(x for v in per.values() for x in v)

    @staticmethod
    def _cond(arr: List[int], age: float, n: float):
        lo = bisect.bisect_right(arr, age)
        hi = bisect.bisect_right(arr, age + n)
        return hi - lo, len(arr) - lo

    def p_free(self, spot, age: float, horizon: float) -> float:
        gk, gn = self._cond(self.glob, age, horizon)
        pg = gk / gn if gn else 0.0
        k, n = self._cond(self.per.get(spot, []), age, horizon)
        return (k + self.w * pg) / (n + self.w)
