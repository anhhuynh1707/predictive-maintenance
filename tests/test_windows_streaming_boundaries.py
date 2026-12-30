"""Unit contracts for streaming's native Windows boundaries (not native Spark QA)."""

from types import SimpleNamespace
from unittest.mock import Mock
import signal

import pytest

from deployment import stream
from deployment.replay import SparkFileLocation


@pytest.mark.parametrize(
    ("native", "uri"),
    [
        (r"C:\machine maintenance\input", "file:///C:/machine maintenance/input"),
        ("hdfs://127.0.0.1:19000/run/input", "hdfs://127.0.0.1:19000/run/input"),
        ("file:/C:/existing/input", "file:/C:/existing/input"),
    ],
)
def test_location_uses_shared_spark_path_and_hadoop_qualified_identity(native, uri):
    # Only the JVM method boundary is mocked; actual Spark/Hadoop path
    # qualification and Windows IO remain separate integration requirements.
    hadoop = Mock()
    path = hadoop.Path.return_value
    fs = path.getFileSystem.return_value
    qualified = fs.makeQualified.return_value
    qualified.toString.return_value = "qualified-by-hadoop"
    context = Mock()
    spark = SimpleNamespace(
        _jvm=SimpleNamespace(org=SimpleNamespace(apache=SimpleNamespace(hadoop=SimpleNamespace(fs=hadoop)))),
        sparkContext=context,
    )
    location = SparkFileLocation(spark, native)
    hadoop.Path.assert_called_once_with(uri)
    path.getFileSystem.assert_called_once_with(context._jsc.hadoopConfiguration.return_value)
    fs.makeQualified.assert_called_once_with(path)
    assert location.uri == "qualified-by-hadoop"


@pytest.mark.parametrize(
    ("windows", "input_uri", "checkpoint_uri", "overlap"),
    [
        (True, "file:/C:/Run/Input", "file:/c:/run/input/Checkpoint", True),
        (True, "file:/c:/run/input/part", "file:/C:/Run/Input", True),
        (True, "file:/C:/Run/Input", "file:/C:/Run/Input", True),
        (True, "file:/C:/Run/Input", "file:/C:/Run/Input2", False),
        (True, "hdfs://localhost/Run/Input", "hdfs://localhost/run/input/checkpoint", False),
        (False, "file:/Run/Input", "file:/run/input/checkpoint", False),
        (False, "file:/run/input", "file:/run/input/checkpoint", True),
    ],
)
def test_source_checkpoint_prefix_guard(monkeypatch, windows, input_uri, checkpoint_uri, overlap):
    monkeypatch.setattr(stream, "is_windows", lambda: windows)
    assert stream.paths_overlap(input_uri, checkpoint_uri) is overlap


def test_optional_windows_break_handler_defers_gateway_calls(monkeypatch):
    # Simulate presence of SIGBREAK even on POSIX. No real console signal is sent.
    # Existing tests exercise real POSIX SIGINT/SIGTERM signals.
    break_signal = getattr(signal, "SIGBREAK", 21)
    monkeypatch.setattr(signal, "SIGBREAK", break_signal, raising=False)
    previous = {kind: object() for kind in (signal.SIGINT, signal.SIGTERM, break_signal)}
    handlers = previous.copy()
    monkeypatch.setattr(signal, "getsignal", lambda kind: handlers[kind])
    monkeypatch.setattr(signal, "signal", lambda kind, handler: handlers.__setitem__(kind, handler))

    argv = [
        "stream", "--model", "model", "--manifest", "manifest.json", "--threshold",
        "threshold.json", "--input", "input", "--checkpoint", "checkpoint",
        "--database", "alerts.sqlite",
    ]
    monkeypatch.setattr("sys.argv", argv)
    trace = Mock()
    spark, query = trace.spark, trace.query
    query.id = "test-query"
    query.isActive = True

    def wait(_timeout):
        handlers[break_signal](break_signal, None)
        query.stop.assert_not_called()
        trace.progress.assert_not_called()
        spark.stop.assert_not_called()
        return False

    query.awaitTermination.side_effect = wait
    monkeypatch.setattr(stream, "spark_session", lambda *_: spark)
    monkeypatch.setattr(stream, "AlertStore", lambda *_: trace.store)
    monkeypatch.setattr(stream, "load_scoring_bundle", lambda *_: SimpleNamespace(model_version="test-model"))
    monkeypatch.setattr(stream, "start_stream", lambda *_, **__: query)
    monkeypatch.setattr(stream, "capture_progress", trace.progress)
    stream.main()

    assert [call[0] for call in trace.mock_calls] == [
        "query.awaitTermination", "query.stop", "progress", "spark.stop",
    ]
    assert handlers == previous
