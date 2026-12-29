"""Independent freeze-policy workload audit tests using synthetic cohorts."""

from __future__ import annotations

import sqlite3

import pytest

from deployment.workload import (
    _candidate_scores,
    bootstrap_ap_interval,
    precision_recall,
    summarize_scores,
    verify_membership,
    verify_sqlite,
    wilson_interval,
)


def test_tied_scores_are_inclusive_and_ap_is_stepwise():
    rows = [(1, 0.9), (1, 0.6), (0, 0.6), (0, 0.1)]
    recall, precision, ap = precision_recall(rows)
    assert recall == [0, 0.5, 1, 1]
    assert precision == [1, 1, 2 / 3, 0.5]
    assert ap == pytest.approx(0.5 + 1 / 3)
    result = summarize_scores(rows, 0.6)
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["detections"] == 2
    assert result["missed_failures"] == 0
    assert result["false_alerts_per_1000_records"] == 250
    assert result["false_positive_rate"] == 0.5


def test_uncertainty_and_no_alerts():
    assert wilson_interval(0, 0) is None
    assert wilson_interval(0, 10)[0] == pytest.approx(0)
    assert wilson_interval(10, 10)[1] == pytest.approx(1)
    with pytest.raises(ValueError):
        wilson_interval(2, 1)
    rows = [(0, .7), (1, .6), (0, .3), (1, .2)]
    result = summarize_scores(rows, 1.0)
    assert result["precision"] == 0
    assert result["conditional_95_percent_intervals"]["precision_wilson"] is None
    assert bootstrap_ap_interval(rows, repetitions=25, seed=42) == bootstrap_ap_interval(
        rows, repetitions=25, seed=42)
    assert bootstrap_ap_interval(rows, repetitions=0, seed=42) is None
    with pytest.raises(ValueError):
        bootstrap_ap_interval(rows, repetitions=-1, seed=42)


def test_rejects_invalid_scores_and_cutoff():
    for invalid in ((0, float("nan")), (1, float("inf")), (0, 1.01), (2, .1)):
        with pytest.raises(ValueError, match="finite failure scores"):
            precision_recall([(1, .7), (0, .2), invalid])
    with pytest.raises(ValueError, match="both classes"):
        summarize_scores([(1, .8)], .5)
    with pytest.raises(ValueError, match="frozen cutoff"):
        summarize_scores([(0, .1), (1, .8)], float("nan"))


def _membership_fixture():
    labels = {"a": 0, "b": 1, "c": 0, "d": 1, "e": 0, "f": 1}
    assignments = [
        {"event_id": event_id, "split": split, "fold": fold, "label": labels[event_id]}
        for event_id, split, fold in [
            ("a", "train", 0), ("b", "train", 1), ("c", "validation", None),
            ("d", "validation", None), ("e", "test", None), ("f", "test", None),
        ]
    ]
    policy = {"development_event_ids": {"train": ["a", "b"], "validation": ["c", "d"]}}
    manifest = {
        "num_folds": 2, "splits": {
            name: {"rows": 2, "failure": 1, "non_failure": 1} for name in ("train", "validation", "test")
        }, "train_folds": {
            "0": {"rows": 1, "failure": 0, "non_failure": 1},
            "1": {"rows": 1, "failure": 1, "non_failure": 0},
        },
    }
    return assignments, labels, policy, manifest


def test_membership_reconciles_and_rejects_leaking_labels_or_folds():
    rows, labels, policy, manifest = _membership_fixture()
    assert verify_membership(rows, labels, policy, manifest) == {
        "train": {"a", "b"}, "validation": {"c", "d"}, "test": {"e", "f"},
    }
    with pytest.raises(ValueError, match="repeated assignment"):
        verify_membership([*rows, rows[-1]], labels, policy, manifest)
    with pytest.raises(ValueError, match="Unknown or relabeled"):
        verify_membership([*rows[:-1], {**rows[-1], "label": 0}], labels, policy, manifest)
    with pytest.raises(ValueError, match="must not have CV folds"):
        verify_membership([*rows[:-1], {**rows[-1], "fold": 0}], labels, policy, manifest)
    policy["development_event_ids"]["validation"] = ["a", "d"]
    with pytest.raises(ValueError, match="membership differs"):
        verify_membership(rows, labels, policy, manifest)


def test_candidate_scores_reject_bad_membership_or_duplicates():
    rows = [
        {"candidate_id": "c", "event_id": "a", "label": 0, "probability": .2},
        {"candidate_id": "c", "event_id": "b", "label": 1, "probability": .8},
        {"candidate_id": "other", "event_id": "a", "label": 0, "probability": .3},
    ]
    labels = {"a": 0, "b": 1}
    assert _candidate_scores(rows, "c", set(labels), labels) == {"a": .2, "b": .8}
    with pytest.raises(ValueError, match="Duplicate score"):
        _candidate_scores([*rows, rows[0]], "c", set(labels), labels)
    with pytest.raises(ValueError, match="lack full cohort"):
        _candidate_scores(rows[:1], "c", set(labels), labels)
    with pytest.raises(ValueError, match="Unexpected score"):
        _candidate_scores(rows, "c", {"a"}, labels)


def test_database_predicts_identical_scores_and_alerts_read_only(tmp_path):
    path = tmp_path / "store.db"
    with sqlite3.connect(path) as connection:
        connection.execute("create table predictions (event_id, probability, threshold, alert_status, model_version)")
        connection.executemany("insert into predictions values (?, ?, ?, ?, ?)", [
            ("a", .8, .5, "acknowledged", "model"), ("b", .2, .5, None, "model")
        ])
    original = path.read_bytes()
    evidence = verify_sqlite(path, "model", .5, {"a": .8, "b": .2})
    assert evidence["rows"] == 2
    assert evidence["max_absolute_score_delta"] == 0
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="Different batch/stream alert"):
        verify_sqlite(path, "model", .5, {"a": .4, "b": .2})
    with pytest.raises(ValueError, match="differ from the complete batch holdout"):
        verify_sqlite(path, "model", .5, {"a": .9, "b": .2})


def test_score_content_digest_is_order_independent_and_exact():
    import math
    from deployment.workload import score_content_digest

    labels = {"a": 0, "b": 0, "c": 1}
    scores = {"a": .2, "b": .4, "c": .8}
    reference = score_content_digest(scores, labels)
    assert score_content_digest(dict(reversed(list(scores.items()))), labels) == reference
    # Swapping equally labeled predictions leaves workload metrics unchanged.
    swapped = {"a": .4, "b": .2, "c": .8}
    assert summarize_scores([(labels[i], s) for i, s in scores.items()], .6) == summarize_scores(
        [(labels[i], s) for i, s in swapped.items()], .6)
    assert score_content_digest(swapped, labels) != reference
    assert score_content_digest({**scores, "a": math.nextafter(.2, 1)}, labels) != reference
    assert score_content_digest(scores, {**labels, "a": 1}) != reference


@pytest.mark.parametrize("changed_cohort", ["validation", "historical_holdout"])
def test_strict_historical_audit_checks_full_score_content_without_sqlite(tmp_path, monkeypatch, changed_cohort):
    import json
    import math
    from deployment import workload

    assignments, labels, policy, manifest = _membership_fixture()
    candidate = workload.RELEASE_CANDIDATE
    cutoff = workload.RELEASE_THRESHOLD
    original = {"validation": {"c": .2, "d": .8}, "historical_holdout": {"e": .2, "f": .8}}
    paths = {
        "validation": tmp_path / "validation/assigned-v4/validation",
        "historical_holdout": tmp_path / "evaluation/test_predictions",
    }
    reference_digests = {name: workload.score_content_digest(scores, labels) for name, scores in original.items()}
    monkeypatch.setattr(workload, "RELEASE_SCORE_SHA256", reference_digests)

    def published_metrics(scores):
        result = summarize_scores([(labels[event_id], score) for event_id, score in scores.items()], cutoff)
        return {**result, "pr_auc": result["average_precision"]}

    policy.update({"model_version": workload.RELEASE_MODEL, "candidate_id": candidate, "threshold": cutoff,
                   "max_false_positive_rate": workload.FPR_BUDGET, "comparison": ">=",
                   "validation": {candidate: published_metrics(original["validation"])}})
    policy_path = tmp_path / "evaluation/threshold.json"
    policy_path.parent.mkdir()
    policy_path.write_text(json.dumps(policy))
    (tmp_path / "evaluation/evaluation.json").write_text(json.dumps({
        "threshold_policy_sha256": workload.sha256_file(policy_path),
        "test": {candidate: published_metrics(original["historical_holdout"])},
    }))
    (tmp_path / "splits").mkdir()
    (tmp_path / "splits/manifest.json").write_text(json.dumps(manifest))
    raw = tmp_path / "raw.csv"
    raw.write_text("synthetic source")
    monkeypatch.setattr(workload, "read_raw_labels", lambda _: labels)
    monkeypatch.setattr(workload, "_plot_pr", lambda *args: None)
    monkeypatch.setattr(workload, "_plot_confusion", lambda *args: None)

    rows_by_path = {tmp_path / "splits/assignments": assignments}
    for name, path in paths.items():
        rows_by_path[path] = [{"candidate_id": candidate, "event_id": event_id,
                              "label": labels[event_id], "probability": score}
                             for event_id, score in original[name].items()]
    monkeypatch.setattr(workload, "read_local_parquet_rows", rows_by_path.__getitem__)
    result = workload.audit_release(raw, tmp_path, tmp_path / "strict-valid", bootstrap=0)
    assert result["matches_reference_score_content"] is True
    assert result["score_content_sha256"] == reference_digests
    assert result["stream_parity"] is None

    row = rows_by_path[paths[changed_cohort]][0]
    row["probability"] = math.nextafter(row["probability"], 1)
    rejected_output = tmp_path / "strict-rejected"
    with pytest.raises(ValueError, match=rf"{changed_cohort} score content differs"):
        workload.audit_release(raw, tmp_path, rejected_output, bootstrap=0)
    assert not rejected_output.exists()

    reproduced = workload.audit_release(raw, tmp_path, tmp_path / "reproduced", bootstrap=0,
                                        allow_reproduced_policy=True)
    assert not reproduced["matches_reference_score_content"]
    assert "reproduced run" in reproduced["scope"]
    assert reproduced["cohorts"] == result["cohorts"]
