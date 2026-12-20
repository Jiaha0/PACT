"""Ordered exchange trading dates; holidays are supplied separately."""

import bisect


class Calendar:
    def __init__(self, days: list[int]):
        self.days = days
        self.idx = {d: i for i, d in enumerate(days)}

    def next_on_or_after(self, d: int) -> int | None:
        i = bisect.bisect_left(self.days, d)
        return self.days[i] if i < len(self.days) else None

    def offset(self, d: int, k: int) -> int | None:
        i = self.idx[d] + k
        return self.days[i] if 0 <= i < len(self.days) else None

    def is_trading(self, d: int) -> bool:
        return d in self.idx
