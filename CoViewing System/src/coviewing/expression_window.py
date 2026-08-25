"""One-second expression voting with time-based face-loss handling."""

from __future__ import annotations

from collections import Counter, deque


class ExpressionWindow:
    def __init__(self, seconds: float = 1.0) -> None:
        self.seconds = seconds
        self._history = deque()

    def add(self, timestamp: float, expression: int) -> None:
        self._history.append((timestamp, expression))
        self._prune(timestamp)

    def majority(self, timestamp: float, current: str) -> str:
        self._prune(timestamp)
        counts = Counter(expression for _, expression in self._history)
        if not counts:
            return current
        winners = [expression for expression, count in counts.items() if count == max(counts.values())]
        return current if len(winners) != 1 else ("happy" if winners[0] == 1 else "default")

    def clear(self) -> None:
        self._history.clear()

    def fps(self, timestamp: float) -> int:
        self._prune(timestamp)
        return len(self._history)

    def _prune(self, timestamp: float) -> None:
        while self._history and timestamp - self._history[0][0] > self.seconds:
            self._history.popleft()
