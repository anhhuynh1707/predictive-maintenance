"""Serve the local maintenance dashboard and acknowledge alerts."""

import argparse
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path

from deployment.alerts import AlertStore


ASSETS = Path(__file__).resolve().parents[1] / "visualizations" / "dashboard"
STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard.js": ("dashboard.js", "text/javascript; charset=utf-8"),
}


def dashboard_snapshot(store):
    predictions = store.predictions(limit=80)
    progress = store.progress(limit=24)
    latency_ms = sorted(
        (datetime.fromisoformat(row["committed_at"]) - datetime.fromisoformat(row["published_at"]))
        .total_seconds() * 1000
        for row in predictions
    )
    return {
        "counts": store.counts(),
        "predictions": predictions,
        "alerts": store.alerts(limit=40),
        "progress": progress,
        "latest_batch": progress[0] if progress else None,
        "recent_p95_latency_ms": latency_ms[math.ceil(len(latency_ms) * 0.95) - 1] if latency_ms else None,
    }


def make_handler(store):
    class DashboardHandler(BaseHTTPRequestHandler):
        def respond(self, code, content, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def respond_json(self, code, content):
            payload = json.dumps(content, allow_nan=False).encode("utf-8")
            self.respond(code, payload, "application/json; charset=utf-8")

        def valid_host(self):
            return self.headers.get("Host", "").split(":", 1)[0] in {"localhost", "127.0.0.1"}

        def do_GET(self):
            if not self.valid_host():
                self.respond_json(HTTPStatus.FORBIDDEN, {"error": "Use a local dashboard address."})
                return
            if self.path == "/api/dashboard":
                self.respond_json(HTTPStatus.OK, dashboard_snapshot(store))
                return
            if self.path not in STATIC_ROUTES:
                self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Page not found."})
                return
            name, content_type = STATIC_ROUTES[self.path]
            self.respond(HTTPStatus.OK, (ASSETS / name).read_bytes(), content_type)

        def do_POST(self):
            if not self.valid_host():
                self.respond_json(HTTPStatus.FORBIDDEN, {"error": "Use a local dashboard address."})
                return
            if self.path != "/api/acknowledge":
                self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Action not found."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get_content_type() != "application/json" or not 0 < length <= 4096:
                    raise ValueError("An acknowledgement requires a small JSON body.")
                data = json.loads(self.rfile.read(length))
                event_id, version = data["event_id"], data["model_version"]
                if not isinstance(event_id, str) or not isinstance(version, str):
                    raise ValueError("The event ID and model version must be strings.")
            except (TypeError, ValueError, KeyError):
                self.respond_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid acknowledgement."})
                return
            if not store.acknowledge(event_id, version):
                self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Alert not found."})
                return
            self.respond_json(HTTPStatus.OK, {"alert_status": "acknowledged"})

    return DashboardHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, help="SQLite database used by the scoring stream.")
    parser.add_argument("--port", default=8765, type=int)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(AlertStore(args.database)))
    print(f"Maintenance dashboard at http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
