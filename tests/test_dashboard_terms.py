"""Verify the operator terminology and compatible dashboard snapshot fields."""

from deployment import alerts
from deployment.alerts import AlertStore
from deployment.monitoring import ASSETS, dashboard_snapshot


def test_dashboard_identifies_score_time_source_and_pipeline_only_latency():
    html = (ASSETS / "index.html").read_text(encoding="utf-8")
    js = (ASSETS / "dashboard.js").read_text(encoding="utf-8")
    assert "<th>Failure score</th>" in html
    assert "<th>Replay event time</th>" in html
    assert "<th>Alert cutoff</th>" in html
    assert "Recent p95 delivery latency" in html
    assert "same-row failure label" in html
    assert "no sensor timestamps" in html
    assert "Warning lead time before a physical failure is not available" in html
    assert "Alert cutoff (latest model)" in js


def test_dashboard_snapshot_keeps_exact_alert_policy_and_latency(tmp_path, monkeypatch):
    times = iter([
        "2026-12-29T03:00:01.000000+00:00",
        "2026-12-29T03:00:01.500000+00:00",
        "2026-12-29T03:00:03.000000+00:00",
    ])
    monkeypatch.setattr(alerts, "utc_now", lambda: next(times))
    store = AlertStore(tmp_path / "fixture.sqlite")
    cutoff = 0.6535234482646377
    replay_time = "2026-12-29T03:00:00.000000+00:00"
    store.write_batch("checkpoint", 0, "fixture-v1", cutoff, [
        {"event_id": "at-cutoff", "event_time": replay_time,
         "published_at": replay_time, "probability": cutoff},
        {"event_id": "under-cutoff", "event_time": replay_time,
         "published_at": replay_time, "probability": cutoff - 1e-10},
    ])

    snapshot = dashboard_snapshot(store)
    assert snapshot["counts"] == {"predictions": 2, "alerts": 1, "open_alerts": 1}
    row = snapshot["alerts"][0]
    assert row["event_id"] == "at-cutoff"
    assert row["probability"] == row["threshold"] == cutoff
    assert row["event_time"] == row["published_at"] == replay_time
    assert row["processing_time"] == "2026-12-29T03:00:01.000000+00:00"
    assert row["committed_at"] == "2026-12-29T03:00:03.000000+00:00"
    assert snapshot["recent_p95_latency_ms"] == 3000
