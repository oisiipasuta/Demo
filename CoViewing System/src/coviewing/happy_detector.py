"""Neutral-baseline Happy motion detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import exp, lgamma, log, log1p, sqrt
from statistics import median
from time import monotonic
from typing import Iterable


HAPPY_INDEX = 1
NEUTRAL_INDEX = 0


def happy_margin(prob_happy: float, prob_neutral: float, epsilon: float = 1e-6) -> float:
    """Return Happy's log-odds against Neutral."""
    return log((float(prob_happy) + epsilon) / (float(prob_neutral) + epsilon))


class MotionWindow:
    """Keep the short motion-only feature window."""

    def __init__(self, seconds: float = 0.5) -> None:
        if seconds <= 0:
            raise ValueError("motion window must be positive")
        self.seconds = seconds
        self._history = deque()

    def add(self, timestamp: float, margin: float, label: int) -> None:
        self._history.append((timestamp, margin, label))
        self._prune(timestamp)

    def features(self, timestamp: float) -> tuple[float, float]:
        self._prune(timestamp)
        margins = [margin for _, margin, _ in self._history]
        if not margins:
            raise RuntimeError("add a motion sample before reading features")
        happy_ratio = sum(label == HAPPY_INDEX for _, _, label in self._history) / len(self._history)
        return median(margins), happy_ratio

    def clear(self) -> None:
        self._history.clear()

    def _prune(self, timestamp: float) -> None:
        while self._history and timestamp - self._history[0][0] > self.seconds:
            self._history.popleft()


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction used by the regularized incomplete beta function."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / max(d, tiny)
    result = d
    for step in range(1, 201):
        m = float(step)
        aa = m * (b - m) * x / ((qam + 2 * m) * (a + 2 * m))
        d, c = 1.0 / max(1.0 + aa * d, tiny), max(1.0 + aa / c, tiny)
        result *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + 2 * m) * (qap + 2 * m))
        d, c = 1.0 / max(1.0 + aa * d, tiny), max(1.0 + aa / c, tiny)
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < 3e-14:
            return result
    return result


def _regularized_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = exp(a * log(x) + b * log1p(-x) - lgamma(a) - lgamma(b) + lgamma(a + b))
    return front * _beta_fraction(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1.0 - front * _beta_fraction(b, a, 1.0 - x) / b


def _student_t_survival(value: float, degrees_of_freedom: float) -> float:
    x = degrees_of_freedom / (degrees_of_freedom + value * value)
    half = 0.5 * _regularized_beta(x, degrees_of_freedom / 2.0, 0.5)
    return half if value >= 0.0 else 1.0 - half


@dataclass(frozen=True)
class Detection:
    tail_probability: float
    happy: bool
    triggered: bool
    absolute_ok: bool
    relative_ok: bool
    bayes_ok: bool
    candidate: bool
    candidate_duration: float
    reset_duration: float
    cooldown_remaining: float
    motion_state: str
    baseline_location: float
    baseline_scale: float


class BayesianHappyDetector:
    """Detect a sustained Happy event relative to a frozen Neutral baseline."""

    def __init__(
        self,
        significance: float = 0.01,
        margin_on: float = 0.0,
        happy_ratio_on: float = 0.60,
        delta_min: float = 1.0,
        on_duration_seconds: float = 0.35,
        reset_margin: float = -1.0,
        reset_duration_seconds: float = 0.8,
        cooldown_seconds: float = 4.0,
        baseline_scale_floor: float = 0.1,
    ) -> None:
        if not 0.0 < significance < 1.0 or not 0.0 <= happy_ratio_on <= 1.0 or min(on_duration_seconds, reset_duration_seconds, cooldown_seconds, baseline_scale_floor) < 0:
            raise ValueError("invalid Happy detection settings")
        self.significance = significance
        self.margin_on = margin_on
        self.happy_ratio_on = happy_ratio_on
        self.delta_min = delta_min
        self.on_duration_seconds = on_duration_seconds
        self.reset_margin = reset_margin
        self.reset_duration_seconds = reset_duration_seconds
        self.cooldown_seconds = cooldown_seconds
        self.baseline_scale_floor = baseline_scale_floor
        self._fitted = False
        self._state = "ARMED"
        self._candidate_duration = 0.0
        self._reset_duration = 0.0
        self._last_update: float | None = None
        self._last_trigger = float("-inf")

    def fit(self, neutral_margins: Iterable[float]) -> None:
        samples = [float(value) for value in neutral_margins]
        if len(samples) < 2:
            raise ValueError("at least two Neutral samples are required")
        count = len(samples)
        mean = sum(samples) / count
        squared_error = sum((sample - mean) ** 2 for sample in samples)
        mu0, kappa0, alpha0, beta0 = 0.0, 0.01, 1.0, 1.0
        self._kappa = kappa0 + count
        self._mu = (kappa0 * mu0 + count * mean) / self._kappa
        self._alpha = alpha0 + count / 2.0
        self._beta = beta0 + squared_error / 2.0 + kappa0 * count * (mean - mu0) ** 2 / (2.0 * self._kappa)
        self._scale = max(sqrt(self._beta * (self._kappa + 1.0) / (self._alpha * self._kappa)), self.baseline_scale_floor)
        self._state = "ARMED"
        self._candidate_duration = self._reset_duration = 0.0
        self._last_update = None
        self._last_trigger = float("-inf")
        self._fitted = True

    def pause(self) -> None:
        """Break timing continuity while face detection is unavailable."""
        self._last_update = None
        self._candidate_duration = 0.0
        self._reset_duration = 0.0

    def update(self, margin_smooth: float, happy_ratio: float, now: float | None = None) -> Detection:
        if not self._fitted:
            raise RuntimeError("fit Neutral samples before predicting")
        timestamp = monotonic() if now is None else now
        duration = 0.0 if self._last_update is None else max(0.0, timestamp - self._last_update)
        self._last_update = timestamp
        tail = _student_t_survival((float(margin_smooth) - self._mu) / self._scale, 2.0 * self._alpha)
        absolute_ok = margin_smooth > self.margin_on and happy_ratio >= self.happy_ratio_on
        relative_ok = margin_smooth - self._mu >= self.delta_min
        bayes_ok = tail < self.significance
        candidate = absolute_ok and relative_ok and bayes_ok
        cooldown_remaining = max(0.0, self._last_trigger + self.cooldown_seconds - timestamp)
        triggered = False
        if self._state == "ARMED":
            self._candidate_duration = self._candidate_duration + duration if candidate else 0.0
            self._reset_duration = 0.0
            if candidate and self._candidate_duration >= self.on_duration_seconds and not cooldown_remaining:
                self._state = "HAPPY_LATCHED"
                self._candidate_duration = 0.0
                self._last_trigger = timestamp
                cooldown_remaining = self.cooldown_seconds
                triggered = True
        else:
            self._candidate_duration = 0.0
            self._reset_duration = self._reset_duration + duration if margin_smooth < self.reset_margin else 0.0
            if self._reset_duration >= self.reset_duration_seconds and not cooldown_remaining:
                self._state = "ARMED"
                self._reset_duration = 0.0
        return Detection(
            tail, self._state == "HAPPY_LATCHED", triggered, absolute_ok, relative_ok, bayes_ok, candidate,
            self._candidate_duration, self._reset_duration, cooldown_remaining, self._state, self._mu, self._scale,
        )
