"""Run one project command on a temporary, single-host Spark standalone cluster."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from importlib.util import find_spec
import json
import ntpath
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from deployment.daemon_control import DaemonControl
from deployment.platform_utils import is_windows, java_executable


HOST = "127.0.0.1"
HTTP = build_opener(ProxyHandler({}))


def read_local_json(url: str) -> dict | list:
    with HTTP.open(url, timeout=3) as response:
        return json.load(response)


def stop_process(process: subprocess.Popen, control: DaemonControl | None = None) -> None:
    if control is not None:
        if process.poll() is not None:
            raise RuntimeError("Windows Spark daemon exited before managed shutdown")
        try:
            control.request()
            code = process.wait(timeout=20)
            if code != 0 or not control.acknowledged():
                raise RuntimeError(f"Windows Spark daemon shutdown not acknowledged (exit {code})")
            control.cleanup()
        except (OSError, subprocess.TimeoutExpired, RuntimeError):
            # A retained Popen handle belongs to this launch, not a looked-up PID.
            # Prevent orphans, but report the forced termination as a failed shutdown.
            if process.poll() is None:
                process.kill()
                process.wait()
            raise
        return
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_daemon(
    stack: ExitStack, command: list[str], log: Path, environment: dict[str, str],
    control: DaemonControl | None = None,
) -> subprocess.Popen:
    output = stack.enter_context(log.open("w", encoding="utf-8"))
    lifecycle = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP, "stdin": subprocess.DEVNULL}
        if control is not None else {}
    )
    process = subprocess.Popen(
        command, stdout=output, stderr=subprocess.STDOUT, env=environment, **lifecycle
    )
    stack.callback(stop_process, process, control)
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


def windows_daemon_command(
    spark_home: Path, main_class: str, args: list[str],
    environment: dict[str, str], control: DaemonControl,
) -> list[str]:
    """Ask the installed Spark launcher for its argv, never execute a shell command."""
    java = java_executable(environment)
    # Spark launcher uses SHELL's presence only to select machine-readable
    # NUL-delimited argv, which the official POSIX launcher also consumes.
    # No shell is executed, and the daemon JVM receives the original environment.
    launch_env = {
        **environment, "SHELL": "argv-output-only",
        "SPARK_HOME": str(spark_home), "SPARK_SCALA_VERSION": "2.13",
    }
    result = subprocess.run(
        [str(java), "-Xmx128m", "-Dfile.encoding=UTF-8", "-Dsun.stdout.encoding=UTF-8",
         "-cp", str(spark_home / "jars" / "*"),
         "org.apache.spark.launcher.Main", main_class, *args],
        capture_output=True, check=True, env=launch_env, timeout=30,
    )
    _, separator, command = result.stdout.partition(b"\0")
    if not separator or not command.endswith(b"\0"):
        raise RuntimeError("Spark launcher did not return NUL-delimited JVM arguments")
    argv = command[1:] if command.startswith(b"\n") else command
    argv = argv[2:] if argv.startswith(b"\r\n") else argv
    values = [part.decode("utf-8") for part in argv[:-1].split(b"\0")]
    if (not values or any(not part for part in values)
            or ntpath.basename(values[0]).lower() not in {"java", "java.exe"}
            or values.count(main_class) != 1):
        raise RuntimeError("Unexpected JVM command from the installed Spark launcher")
    index = values.index(main_class)
    if values[index + 1:] != args:
        raise RuntimeError("Spark launcher changed the requested daemon arguments")
    # Preserve Spark's JVM memory, classpath and Java module flags.
    return [str(java), *values[1:index], *control.args(main_class, *args)]


def run_cluster(args: argparse.Namespace) -> int:
    spark_package = find_spec("pyspark")
    if spark_package is None or spark_package.origin is None:
        raise RuntimeError("Install the pinned PySpark package before starting workers.")
    spark_home = Path(spark_package.origin).parent
    spark_class = str(spark_home / "bin" / "spark-class")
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
    if is_windows():
        environment["SPARK_HOME"] = str(spark_home)
        environment["SPARK_SCALA_VERSION"] = "2.13"

    with ExitStack() as stack:
        def daemon(main_class, name, argv):
            control = DaemonControl.create(logs, name) if is_windows() else None
            command = (
                windows_daemon_command(spark_home, main_class, argv, environment, control)
                if control is not None else [spark_class, main_class, *argv]
            )
            return start_daemon(stack, command, logs / f"{name}.log", environment, control)

        master = daemon("org.apache.spark.deploy.master.Master", "master", [
            "--host", HOST, "--port", str(args.rpc_port), "--webui-port", str(args.ui_port),
        ])
        wait_for_workers(master_ui, [master], 0)
        daemons = [master]
        for index in range(1, args.workers + 1):
            daemons.append(daemon("org.apache.spark.deploy.worker.Worker", f"worker-{index}", [
                "--host", HOST, "--webui-port", str(args.ui_port + index),
                "--cores", "1", "--memory", "768m",
                "--work-dir", str(logs / f"worker-{index}"), master_url,
            ]))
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
