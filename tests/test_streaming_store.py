import tempfile
import unittest
from pathlib import Path

from deployment.alerts import AlertStore
from deployment.monitoring import dashboard_snapshot


class StreamingStoreTests(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.path = Path(self.workspace.name) / "predictions.db"
        self.store = AlertStore(self.path)

    def test_retried_batch_and_replayed_events_preserve_acknowledgement(self):
        rows = [self.reading("synthetic-a", 0.9), self.reading("synthetic-b", 0.1)]
        self.store.write_batch("checkpoint", 0, "synthetic-v1", 0.7, rows)
        self.assertTrue(self.store.acknowledge("synthetic-a", "synthetic-v1"))
        restored = AlertStore(self.path)
        restored.write_batch("checkpoint", 0, "synthetic-v1", 0.7, rows)
        restored.write_batch("checkpoint", 1, "synthetic-v1", 0.7, rows)
        self.assertEqual(restored.counts(), {"predictions": 2, "alerts": 1, "open_alerts": 0})
        snapshot = dashboard_snapshot(restored)
        self.assertEqual(snapshot["alerts"][0]["alert_status"], "acknowledged")
        self.assertIsNotNone(snapshot["alerts"][0]["acknowledged_at"])
        self.assertIsNotNone(snapshot["recent_p95_latency_ms"])

    def test_invalid_prediction_rolls_back_entire_batch(self):
        with self.assertRaises(ValueError):
            self.store.write_batch("checkpoint", 0, "synthetic-v1", 0.7, [
                self.reading("synthetic-a", 0.9), self.reading("synthetic-b", float("nan")),
            ])
        self.assertEqual(self.store.counts()["predictions"], 0)

    def test_checkpoint_binding_rejects_policy_change(self):
        self.store.bind_stream("checkpoint", "source", "model", "synthetic-v1", 0.7)
        with self.assertRaises(ValueError):
            self.store.bind_stream("checkpoint", "source", "model", "synthetic-v1", 0.6)

    @staticmethod
    def reading(event_id, probability):
        return {
            "event_id": event_id,
            "event_time": "2026-01-01T12:00:00.000000Z",
            "published_at": "2026-01-01T12:00:01.000000Z",
            "probability": probability,
        }
