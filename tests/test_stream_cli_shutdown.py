from contextlib import redirect_stdout
from io import StringIO
import signal
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from deployment.stream import main


class StreamShutdownTests(unittest.TestCase):
    def test_signal_defers_gateway_calls_until_wait_returns(self):
        argv = [
            "stream", "--model", "model", "--manifest", "manifest.json",
            "--threshold", "threshold.json", "--input", "input", "--checkpoint", "checkpoint",
            "--database", "alerts.sqlite",
        ]
        for kind in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(kind=kind):
                previous_handler = signal.getsignal(kind)
                trace = Mock()
                spark, query = trace.spark, trace.query
                query.id = "test-query"
                query.isActive = True

                def wait(_timeout):
                    signal.raise_signal(kind)
                    query.stop.assert_not_called()
                    trace.progress.assert_not_called()
                    spark.stop.assert_not_called()
                    return False

                query.awaitTermination.side_effect = wait
                bundle = SimpleNamespace(model_version="test-model")
                with (
                    patch("sys.argv", argv), patch("deployment.stream.spark_session", return_value=spark),
                    patch("deployment.stream.AlertStore", return_value=trace.store),
                    patch("deployment.stream.load_scoring_bundle", return_value=bundle),
                    patch("deployment.stream.start_stream", return_value=query),
                    patch("deployment.stream.capture_progress", trace.progress), redirect_stdout(StringIO()) as out,
                ):
                    main()

                self.assertEqual(
                    [call[0] for call in trace.mock_calls],
                    ["query.awaitTermination", "query.stop", "progress", "spark.stop"],
                )
                self.assertEqual(signal.getsignal(kind), previous_handler)
                self.assertIn("Stopping the stream", out.getvalue())
