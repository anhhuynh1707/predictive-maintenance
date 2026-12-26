"""Check benchmark calculations independently of Spark timing variability."""

from datetime import datetime, timedelta, timezone

import pytest

from deployment.benchmark import replay_metrics, same_scores


def instant(milliseconds):
    return (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=milliseconds)).isoformat()


def test_metrics_use_visibility_and_durable_commit():
    metrics = replay_metrics(
        [(('a', 'b'), instant(0)), (('c', 'd'), instant(100))],
        [{"event_id": event_id, "committed_at": instant(commit), "processing_time": instant(0), "alert_status": status}
         for event_id, commit, status in (
             ("a", 200, None), ("b", 200, "open"), ("c", 300, None), ("d", 300, None),
         )],
    )
    assert metrics["latency_p50_ms"] == pytest.approx(200, abs=0.001)
    assert metrics["latency_p95_ms"] == pytest.approx(200, abs=0.001)
    assert metrics["peak_backlog_rows"] == 4
    assert metrics["backlog_after_final_commit_rows"] == 0
    assert metrics["drain_after_last_publish_ms"] == pytest.approx(200, abs=0.001)
    assert metrics["sustained_rows_per_second"] == pytest.approx(4 / 0.3, abs=0.001)
    assert metrics["alerts"] == 1


def test_mismatched_replay_rows_are_rejected():
    predictions = [{"event_id": "different", "committed_at": instant(200)}]
    with pytest.raises(ValueError, match="prediction IDs differ"):
        replay_metrics([(("a",), instant(0))], predictions)


def test_invariance_checks_probability_and_alert_decision():
    assert same_scores({"event": (0.31, True)}, {"event": (0.31 + 1e-12, True)})
    assert not same_scores({"event": (0.31, True)}, {"event": (0.31, False)})
    assert not same_scores({"event": (0.31, True)}, {"other": (0.31, True)})
