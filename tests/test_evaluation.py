"""Tests using synthetic scores, independent of the assigned dataset and Spark runtime."""

from __future__ import annotations

import json

import pytest

from deployment.evaluate import evaluate_holdout, freeze_from_scores, score_groups
from deployment.threshold import BinaryScores, select_alert_threshold


CANDIDATES = [
    {"candidate_id": "majority", "family": "Majority baseline"},
    {"candidate_id": "raw", "family": "Logistic regression", "model_version": "synthetic-raw"},
    {"candidate_id": "engineered", "family": "Logistic regression", "model_version": "synthetic-engineered"},
    {"candidate_id": "tree", "family": "Random forest", "model_version": "synthetic-tree"},
]


def scores(split, values, fold=None):
    return [{"candidate_id": candidate, "event_id": f"{split}-{index}", "label": float(index < 2),
             "probability": probability, **({"fold": fold} if fold is not None else {})}
            for candidate, probabilities in values.items() for index, probability in enumerate(probabilities)]


def synthetic_scores():
    oof = [row for fold in range(3) for row in scores(f"training-{fold}", {
        "majority": [0, 0, 0, 0], "raw": [0.75, 0.15, 0.55, 0.4],
        "engineered": [0.85, 0.75, 0.55, 0.4], "tree": [0.9, 0.4, 0.6, 0.3],
    }, fold=fold)]
    validation = scores("validation", {
        "majority": [0, 0, 0, 0], "engineered": [0.95, 0.7, 0.55, 0.3], "tree": [0.9, 0.4, 0.6, 0.3],
    })
    test = scores("held-out", {
        "majority": [0, 0, 0, 0], "engineered": [0.9, 0.5, 0.75, 0.15], "tree": [0.95, 0.9, 0.65, 0.1],
    })
    return oof, validation, test


def test_ties_and_binary_metrics():
    tied = BinaryScores([(0, 0.5), (0, 0.5), (1, 0.5), (0, 0.5)])
    assert tied.pr_auc() == pytest.approx(0.25)
    assert tied.roc_auc() == pytest.approx(0.5)
    no_alerts = tied.at_threshold(1.0).metrics()
    assert no_alerts["confusion_matrix"] == [[3, 0], [1, 0]]
    assert no_alerts["accuracy"] == 0.75
    assert no_alerts["precision"] == no_alerts["recall"] == no_alerts["f1"] == 0
    assert tied.at_threshold(0.5).metrics()["confusion_matrix"] == [[0, 3], [0, 1]]


def test_validation_budget_uses_best_attainable_recall():
    validation = BinaryScores([(1, 0.9), (0, 0.8), (1, 0.8), (1, 0.4), (0, 0.2)])
    conservative = select_alert_threshold(validation, 0.05)
    assert conservative.threshold == 0.9
    assert conservative.recall == pytest.approx(1 / 3)
    budget = select_alert_threshold(validation, 0.5)
    assert budget.threshold == 0.4
    assert budget.recall == 1 and budget.false_positive_rate == 0.5
    with pytest.raises(ValueError, match="No threshold"):
        select_alert_threshold(BinaryScores([(0, 1), (1, 1)]), 0.05)


def test_model_and_all_thresholds_are_frozen_before_test(tmp_path):
    oof, validation, test = synthetic_scores()
    policy_file = tmp_path / "threshold.json"
    report_file = tmp_path / "evaluation.json"
    with pytest.raises(FileNotFoundError):
        evaluate_holdout(policy_file, test, report_file)
    frozen = freeze_from_scores(oof, validation, CANDIDATES, policy_file)
    assert frozen["candidate_id"] == "engineered"
    assert frozen["threshold"] == 0.7
    assert frozen["validation"]["tree"]["threshold"] == 0.9
    assert frozen["cross_validation"]["engineered"]["sd_pr_auc"] == 0
    contents = policy_file.read_bytes()
    figures = tmp_path / "figures"
    report = evaluate_holdout(policy_file, test, report_file, figures_dir=figures)
    assert policy_file.read_bytes() == contents
    assert report["selected_candidate"] == "engineered"
    assert report["test"]["tree"]["pr_auc"] > report["test"]["engineered"]["pr_auc"]
    selected = report["test"]["engineered"]
    assert selected["confusion_matrix"] == [[1, 1], [1, 1]]
    assert selected["accuracy"] == selected["precision"] == selected["recall"] == selected["f1"] == 0.5
    assert json.loads(report_file.read_text()) == report
    assert sorted(path.name for path in figures.iterdir()) == [
        "confusion_matrix.png", "model_comparison.png", "precision_recall.png", "roc_curve.png", "threshold_analysis.png",
    ]
    assert all(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for path in figures.iterdir())
    with pytest.raises(FileExistsError):
        freeze_from_scores(oof, validation, CANDIDATES, policy_file)
    assert policy_file.read_bytes() == contents


def test_rejects_empty_inconsistent_and_leaked_scores(tmp_path):
    oof, validation, _ = synthetic_scores()
    policy = tmp_path / "threshold.json"
    with pytest.raises(ValueError, match="No score rows"):
        freeze_from_scores(oof, [], CANDIDATES, policy)
    with pytest.raises(ValueError, match="Inconsistent event coverage"):
        score_groups(validation[1:])
    with pytest.raises(ValueError, match="Duplicate score"):
        score_groups([*validation, validation[0]])
    with pytest.raises(ValueError, match="both failure"):
        BinaryScores([(0, 0.3)])
    invalid = [{**validation[0], "probability": float("nan")}, *validation[1:]]
    with pytest.raises(ValueError, match="finite probability"):
        score_groups(invalid)
    overlapping = [{**row, "event_id": row["event_id"].replace("validation", "training-0")} for row in validation]
    with pytest.raises(ValueError, match="Training and validation event IDs overlap"):
        freeze_from_scores(oof, overlapping, CANDIDATES, policy)
    freeze_from_scores(oof, validation, CANDIDATES, policy)
    with pytest.raises(ValueError, match="Held-out test overlaps development data"):
        evaluate_holdout(policy, validation, tmp_path / "evaluation.json")
