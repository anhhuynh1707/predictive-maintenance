"""Durable, idempotent predictions and a local maintenance inbox."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class AlertStore:
    """Use one local SQLite database per demo or benchmark on the Spark driver."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS stream_bindings (
                    checkpoint_uri TEXT PRIMARY KEY,
                    input_uri TEXT NOT NULL,
                    model_uri TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    threshold REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sink_batches (
                    checkpoint_uri TEXT NOT NULL,
                    batch_id INTEGER NOT NULL,
                    committed_at TEXT NOT NULL,
                    PRIMARY KEY (checkpoint_uri, batch_id)
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    event_id TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    published_at TEXT NOT NULL,
                    processing_time TEXT NOT NULL,
                    probability REAL NOT NULL,
                    threshold REAL NOT NULL,
                    checkpoint_uri TEXT NOT NULL,
                    batch_id INTEGER NOT NULL,
                    alert_status TEXT CHECK (alert_status IN ('open', 'acknowledged')),
                    acknowledged_at TEXT,
                    PRIMARY KEY (event_id, model_version)
                );
                CREATE INDEX IF NOT EXISTS predictions_processing_time
                    ON predictions (processing_time DESC);
                CREATE INDEX IF NOT EXISTS predictions_alert_time
                    ON predictions (alert_status, processing_time DESC)
                    WHERE alert_status IS NOT NULL;
                CREATE TABLE IF NOT EXISTS query_progress (
                    query_id TEXT NOT NULL,
                    batch_id INTEGER NOT NULL,
                    observed_at TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (query_id, batch_id)
                );
                """
            )

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def bind_stream(self, checkpoint_uri, input_uri, model_uri, model_version, threshold):
        """Keep a checkpoint tied to its source and frozen scoring policy."""
        identity = (input_uri, model_uri, model_version, threshold)
        with self._connection() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO stream_bindings VALUES (?, ?, ?, ?, ?)",
                (checkpoint_uri, *identity),
            )
            existing = connection.execute(
                """SELECT input_uri, model_uri, model_version, threshold
                   FROM stream_bindings WHERE checkpoint_uri = ?""",
                (checkpoint_uri,),
            ).fetchone()
            if tuple(existing) != identity:
                raise ValueError("Use a new checkpoint when changing the stream source or model policy.")

    def has_binding(self, checkpoint_uri):
        with self._connection() as connection:
            return connection.execute(
                "SELECT 1 FROM stream_bindings WHERE checkpoint_uri = ?", (checkpoint_uri,)
            ).fetchone() is not None

    def write_batch(self, checkpoint_uri, batch_id, model_version, threshold, rows):
        """Commit batch results and inbox entries together without resetting acknowledgements."""
        with self._connection() as connection:
            # Only one driver writes a query. This also serializes concurrent attempts at its sink.
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM sink_batches WHERE checkpoint_uri = ? AND batch_id = ?",
                (checkpoint_uri, batch_id),
            ).fetchone():
                return

            def values():
                for row in rows:
                    event_id = row["event_id"]
                    probability = row["probability"]
                    if not event_id or not row["event_time"] or not row["published_at"]:
                        raise ValueError("Every prediction requires an event ID and two valid input times.")
                    if probability is None or not math.isfinite(probability) or not 0 <= probability <= 1:
                        raise ValueError(f"Invalid probability for event {event_id}.")
                    yield (
                        event_id, model_version, row["event_time"], row["published_at"],
                        utc_now(), probability, threshold, checkpoint_uri, batch_id,
                        "open" if probability >= threshold else None,
                    )

            connection.executemany(
                """INSERT INTO predictions (
                       event_id, model_version, event_time, published_at, processing_time,
                       probability, threshold, checkpoint_uri, batch_id, alert_status
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT (event_id, model_version) DO NOTHING""",
                values(),
            )
            connection.execute(
                "INSERT INTO sink_batches VALUES (?, ?, ?)", (checkpoint_uri, batch_id, utc_now())
            )

    def counts(self):
        with self._connection() as connection:
            row = connection.execute(
                """SELECT count(*) AS predictions, count(alert_status) AS alerts,
                          count(CASE WHEN alert_status = 'open' THEN 1 END) AS open_alerts
                   FROM predictions"""
            ).fetchone()
            return dict(row)

    def predictions(self, *, limit=None):
        return self._results(alerts_only=False, limit=limit)

    def alerts(self, *, limit=None):
        return self._results(alerts_only=True, limit=limit)

    def _results(self, *, alerts_only, limit):
        filters = "WHERE p.alert_status IS NOT NULL" if alerts_only else ""
        with self._connection() as connection:
            rows = connection.execute(
                f"""SELECT p.*, b.committed_at FROM predictions AS p
                    JOIN sink_batches AS b USING (checkpoint_uri, batch_id)
                    {filters} ORDER BY p.processing_time DESC, p.event_id DESC LIMIT ?""",
                (-1 if limit is None else limit,),
            )
            return [dict(row) for row in rows]

    def acknowledge(self, event_id, model_version):
        with self._connection() as connection:
            result = connection.execute(
                """UPDATE predictions SET alert_status = 'acknowledged',
                          acknowledged_at = coalesce(acknowledged_at, ?)
                   WHERE event_id = ? AND model_version = ? AND alert_status IS NOT NULL""",
                (utc_now(), event_id, model_version),
            )
            return result.rowcount == 1

    def record_progress(self, entries):
        with self._connection() as connection:
            connection.executemany(
                "INSERT OR IGNORE INTO query_progress VALUES (?, ?, ?, ?)",
                (
                    (entry["id"], entry["batchId"], utc_now(), json.dumps(entry, allow_nan=False))
                    for entry in entries if entry.get("numInputRows", 0) > 0
                ),
            )

    def progress(self, *, limit=None):
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT payload FROM query_progress ORDER BY observed_at DESC, batch_id DESC LIMIT ?",
                (-1 if limit is None else limit,),
            )
            return [json.loads(row["payload"]) for row in rows]
