"""Run one project command on a temporary, single-host Spark standalone cluster."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


HOST = "127.0.0.1"
HTTP = build_opener(ProxyHandler({}))


def read_local_json(url: str) -> dict | list:
    with HTTP.open(url, timeout=3) as response:
        return json.load(response)


def stop_process(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_daemon(
    stack: ExitStack, command: list[str], log: Path, environment: dict[str, str]
) -> subprocess.Popen:
    output = stack.enter_context(log.open("w", encoding="utf-8"))
    process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=environment)
    stack.callback(stop_process, process)
    return process


def wait_for_workers(master_ui: str, daemons: list[subprocess.Popen], expected: int) -> dict:
    deadline = time.monotonic() + 55
    while time.monotonic() < deadline:
        if any(daemon.poll() is not None for daemon in daemons):
            raise RuntimeError("A Spark standalone daemon exited. Inspect the cluster logs.")
        try:
            status = read_local_json(f"{master_ui}/json/")
            alive = [worker for worker in status["workers"] if worker["state"] == "ALIVE"]
            if len(alive) == expected:
                return status
        except (URLError, TimeoutError):
            pass
        time.sleep(0.4)
    raise TimeoutError(f"Expected {expected} registered Spark workers. Inspect the cluster logs.")


def run_cluster(args: argparse.Namespace) -> int:
    spark_package = find_spec("pyspark")
    if spark_package is None or spark_package.origin is None:
        raise RuntimeError("Install the pinned PySpark package before starting workers.")
    spark_class = str(Path(spark_package.origin).parent / "bin" / "spark-class")
    logs = args.logs.resolve()
    logs.mkdir(parents=True, exist_ok=True)
    master_url = f"spark://{HOST}:{args.rpc_port}"
    master_ui = f"http://{HOST}:{args.ui_port}"
    environment = dict(os.environ)
    environment.setdefault("SPARK_EXECUTOR_MEMORY", "512m")
    environment.setdefault("SPARK_DRIVER_MEMORY", "768m")
    environment.update({
        "SPARK_LOCAL_IP": HOST,
        "SPARK_DAEMON_MEMORY": "256m",
        "SPARK_MASTER": master_url,
        "PREDICTIVE_MAINTENANCE_SPARK_MASTER": master_url,
        "PROJECT5_SPARK_MASTER": master_url,
        "PREDICTIVE_MAINTENANCE_SPARK_CORES_MAX": str(args.workers),
        "PROJECT5_SPARK_CORES_MAX": str(args.workers),
        "PYSPARK_PYTHON": args.python,
    })
    with ExitStack() as stack:
        master = start_daemon(stack, [
            spark_class, "org.apache.spark.deploy.master.Master",
            "--host", HOST, "--port", str(args.rpc_port), "--webui-port", str(args.ui_port),
        ], logs / "master.log", environment)
        wait_for_workers(master_ui, [master], 0)
        daemons = [master]
        for index in range(1, args.workers + 1):
            daemons.append(start_daemon(stack, [
                spark_class, "org.apache.spark.deploy.worker.Worker",
                "--host", HOST, "--webui-port", str(args.ui_port + index),
                "--cores", "1", "--memory", "768m",
                "--work-dir", str(logs / f"worker-{index}"), master_url,
            ], logs / f"worker-{index}.log", environment))
        status = wait_for_workers(master_ui, daemons, args.workers)
        evidence = {
            "master": master_url,
            "topology": "single host",
            "workers": [
                {key: worker[key] for key in ("id", "host", "port", "cores", "memory", "state")}
                for worker in status["workers"]
            ],
        }
        (logs / "worker_registration.json").write_text(json.dumps(evidence, indent=2) + "\n")
        return subprocess.run(args.command, env=environment, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--rpc-port", type=int, default=17077)
    parser.add_argument("--ui-port", type=int, default=18080)
    parser.add_argument("--logs", type=Path, default=Path("runtime/standalone"))
    parser.add_argument("--python", default=sys.executable, help="Executor Python interpreter")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if not args.command:
        parser.error("pass a project command after --")
    return run_cluster(args)


if __name__ == "__main__":
    raise SystemExit(main())
