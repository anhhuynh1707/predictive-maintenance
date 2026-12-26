"""Calculate binary alert metrics and select an operating point using validation data."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
import math
from typing import Iterable


@dataclass(frozen=True)
class OperatingPoint:
    threshold: float
    true_positive: int
    false_positive: int
    positive: int
    negative: int

    @property
    def precision(self) -> float:
        alerts = self.true_positive + self.false_positive
        return self.true_positive / alerts if alerts else 0.0

    @property
    def recall(self) -> float:
        return self.true_positive / self.positive

    @property
    def false_positive_rate(self) -> float:
        return self.false_positive / self.negative

    def metrics(self) -> dict:
        false_negative = self.positive - self.true_positive
        true_negative = self.negative - self.false_positive
        rows = self.positive + self.negative
        f1_denominator = 2 * self.true_positive + self.false_positive + false_negative
        return {
            "threshold": self.threshold,
            "rows": rows,
            "positive": self.positive,
            "negative": self.negative,
            "accuracy": (self.true_positive + true_negative) / rows,
            "precision": self.precision,
            "recall": self.recall,
            "f1": 2 * self.true_positive / f1_denominator,
            "false_positive_rate": self.false_positive_rate,
            "alert_rate": (self.true_positive + self.false_positive) / rows,
            "confusion_matrix": [[true_negative, self.false_positive], [false_negative, self.true_positive]],
        }


class BinaryScores:
    """Represent tied scores as one attainable point per inclusive threshold."""

    def __init__(self, rows: Iterable[tuple[float, float]]):
        observations = tuple(rows)
        if any(label not in (0, 1) or not 0 <= score <= 1 for label, score in observations):
            raise ValueError("Scores require binary labels and probabilities in [0, 1]")
        self.positive = sum(int(label) for label, _ in observations)
        self.negative = len(observations) - self.positive
        if not self.positive or not self.negative:
            raise ValueError("Score evaluation requires both failure and non-failure records")

        ordered = sorted(observations, key=lambda row: row[1], reverse=True)
        true_positive = false_positive = 0
        points = []
        for threshold, group in groupby(ordered, key=lambda row: row[1]):
            for label, _ in group:
                true_positive += int(label)
                false_positive += 1 - int(label)
            points.append(OperatingPoint(threshold, true_positive, false_positive, self.positive, self.negative))
        self.points = tuple(points)

    def at_threshold(self, threshold: float) -> OperatingPoint:
        """Apply the same probability >= threshold rule as the stream."""
        if not 0 <= threshold <= 1:
            raise ValueError("Alert threshold must be in [0, 1]")
        point = OperatingPoint(threshold, 0, 0, self.positive, self.negative)
        for candidate in self.points:
            if candidate.threshold < threshold:
                break
            point = OperatingPoint(
                threshold, candidate.true_positive, candidate.false_positive, self.positive, self.negative,
            )
        return point

    def operational_points(self) -> list[OperatingPoint]:
        points = list(self.points)
        if points[0].threshold < 1.0:
            points.insert(0, OperatingPoint(1.0, 0, 0, self.positive, self.negative))
        return points

    def pr_auc(self) -> float:
        """Integrate the stepwise precision–recall curve (average precision)."""
        previous_true_positive = 0
        terms = []
        for point in self.points:
            terms.append((point.true_positive - previous_true_positive) / self.positive * point.precision)
            previous_true_positive = point.true_positive
        return math.fsum(terms)

    def roc_auc(self) -> float:
        previous_false_positive_rate = previous_recall = 0.0
        terms = []
        for point in self.points:
            width = point.false_positive_rate - previous_false_positive_rate
            terms.append(width * (point.recall + previous_recall) / 2)
            previous_false_positive_rate = point.false_positive_rate
            previous_recall = point.recall
        return math.fsum(terms)


def select_alert_threshold(scores: BinaryScores, max_false_positive_rate: float = 0.05) -> OperatingPoint:
    """Maximize validation recall within the assumed non-failure false alert budget."""
    if not 0 <= max_false_positive_rate <= 1:
        raise ValueError("False-positive rate budget must be in [0, 1]")
    feasible = [point for point in scores.operational_points() if point.false_positive_rate <= max_false_positive_rate]
    if not feasible:
        raise ValueError("No threshold in [0, 1] meets the validation false-positive rate budget")
    return max(feasible, key=lambda point: (point.recall, point.precision, point.threshold))
