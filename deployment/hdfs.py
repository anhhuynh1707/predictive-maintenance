"""Manage a loopback-only, pseudo-distributed HDFS development instance."""

import argparse
import json
import math
import os
from pathlib import Path
from shutil import copyfile, copytree, which
import signal
import subprocess
import time
from xml.etree.ElementTree import Element, SubElement, tostring

from deployment.daemon_control import DaemonControl
from deployment.platform_utils import is_windows, java_executable


ROOT = Path(__file__).resolve().parents[1]
HDFS_URI = "hdfs://127.0.0.1:19000"
DAEMONS = {
    "namenode": "org.apache.hadoop.hdfs.server.namenode.NameNode",
    "datanode": "org.apache.hadoop.hdfs.server.datanode.DataNode",
}


def write_config(path, settings):
    root = Element("configuration")
    for name, value in settings.items():
        prop = SubElement(root, "property")
        SubElement(prop, "name").text = name
        SubElement(prop, "value").text = str(value)
    path.write_bytes(tostring(root, encoding="utf-8", xml_declaration=True))


def configure(runtime):
    conf = runtime / "conf"
    conf.mkdir(parents=True, exist_ok=True)
    copyfile(ROOT / "deployment/config/hdfs-log4j.properties", conf / "log4j.properties")
    write_config(conf / "core-site.xml", {
        "fs.defaultFS": HDFS_URI,
        "hadoop.tmp.dir": runtime / "tmp",
    })
    write_config(conf / "hdfs-site.xml", {
        # HDFS config parses java.net.URI (as opposed to Hadoop Path(String));
        # percent-encoded spaces here must remain encoded.
        "dfs.namenode.name.dir": (runtime / "name").as_uri(),
        "dfs.datanode.data.dir": (runtime / "data").as_uri(),
        "dfs.replication": 1,
        "dfs.namenode.safemode.extension": 0,
        "dfs.namenode.http-address": "127.0.0.1:19870",
        "dfs.datanode.address": "127.0.0.1:19866",
        "dfs.datanode.ipc.address": "127.0.0.1:19867",
        "dfs.datanode.http.address": "127.0.0.1:19864",
    })
    return conf


def windows_hadoop_bin():
    home = os.environ.get("HADOOP_HOME")
    if not home:
        raise RuntimeError("Native Windows HDFS needs HADOOP_HOME set to the verified Hadoop distribution.")
    bin_dir = Path(home).expanduser().resolve() / "bin"
    if not all((bin_dir / name).is_file() for name in ("winutils.exe", "hadoop.dll")):
        raise RuntimeError(
            "Hadoop Windows native executables/libraries are missing. Build matching "
            "Hadoop 3.5.0 Windows native binaries from the official Apache source; "
            "do not download unverified winutils.exe binaries."
        )
    return bin_dir


def java_command(runtime, conf, main_class, control=None):
    java = str(java_executable())
    classpath = os.pathsep.join((str(conf), str(runtime / "jars" / "*")))
    native_options = []
    if is_windows():
        native_bin = windows_hadoop_bin()
        native_options = [f"-Dhadoop.home.dir={native_bin.parent}", f"-Djava.library.path={native_bin}"]
    return [java, "-Xmx384m", *native_options, f"-Dpredictive.maintenance.hdfs.runtime={runtime}",
            "-cp", classpath, *(control.args(main_class) if control else [main_class])]


def windows_psutil():
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError(
            "Native Windows HDFS needs psutil for process ownership checks; "
            "install requirements-benchmark.txt in the project environment."
        ) from exc
    return psutil


def managed_windows_daemon(runtime, name):
    """Return only a live, exactly identified process from our durable record."""
    pidfile = runtime / f"{name}.pid"
    if not pidfile.is_file():
        return None
    psutil = windows_psutil()
    try:
        record = json.loads(pidfile.read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or type(record.get("pid")) is not int
                or record["pid"] <= 0 or type(record.get("created")) not in (int, float)
                or not math.isfinite(record["created"]) or record["created"] <= 0
                or not isinstance(record.get("token"), str)):
            raise ValueError("Invalid process record fields")
        control = DaemonControl(runtime, name, record["token"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid Windows daemon record {pidfile}; refusing to stop any PID.") from exc
    try:
        process = psutil.Process(record["pid"])
        if process.create_time() != record["created"] or not process.is_running():
            return None  # Stale or reused PID.
        argv = process.cmdline()
        marker = f"-Dpredictive.maintenance.hdfs.runtime={runtime}"
        expected_args = control.args(DAEMONS[name])
        if (marker not in argv or argv[-len(expected_args):] != expected_args
                or not process.is_running()):
            raise RuntimeError(f"Process identity differs from {pidfile}; refusing to manage PID {process.pid}.")
        return process, control
    except psutil.NoSuchProcess:
        return None
    except psutil.AccessDenied as exc:
        raise RuntimeError(f"Cannot verify ownership from {pidfile}; refusing to manage PID.") from exc


def write_windows_record(runtime, name, pid, control):
    psutil = windows_psutil()
    proc = psutil.Process(pid)
    pidfile = runtime / f"{name}.pid"
    record = json.dumps({
        "pid": pid, "created": proc.create_time(), "token": control.token,
    })
    # Never overwrite a competing or stale ownership record. An interrupted
    # write fails closed, rather than making an unrelated PID manageable.
    with pidfile.open("x", encoding="utf-8") as out:
        out.write(record)
        out.flush()
        os.fsync(out.fileno())


def stop_windows_daemon(runtime, name):
    managed = managed_windows_daemon(runtime, name)
    if managed is None:
        if (runtime / f"{name}.pid").exists():
            raise RuntimeError(
                f"{name}: stale or unexpectedly exited process record. "
                "No shutdown was verified; inspect logs and remove the record only after checking it."
            )
        print(f"{name}: no managed process recorded; no shutdown performed")
        return
    process, control = managed
    control.request()
    psutil = windows_psutil()
    try:
        exit_code = process.wait(timeout=45)
    except psutil.TimeoutExpired as exc:
        raise RuntimeError(
            f"{name} PID {process.pid} did not exit on managed shutdown; "
            "no forced termination attempted. Inspect daemon logs."
        ) from exc
    if not control.acknowledged() or exit_code != 0:
        raise RuntimeError(f"{name} shutdown not confirmed (exit {exit_code}); inspect daemon logs.")
    control.cleanup()
    print(f"{name}: JVM shutdown requested, acknowledged and exit observed")
    (runtime / f"{name}.pid").unlink(missing_ok=True)


def managed_pid(runtime, name):
    if is_windows():
        managed = managed_windows_daemon(runtime, name)
        return managed[0].pid if managed else None
    pidfile = runtime / f"{name}.pid"
    if not pidfile.is_file():
        return None
    pid = int(pidfile.read_text(encoding="utf-8"))
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "command="], capture_output=True,
        text=True, check=False,
    )
    markers = (f"-Dpredictive.maintenance.hdfs.runtime={runtime}", f"-Dproject5.hdfs.runtime={runtime}")
    if DAEMONS[name] in result.stdout and any(marker in result.stdout for marker in markers):
        return pid
    return None


def stop_daemon(runtime, name):
    if is_windows():
        return stop_windows_daemon(runtime, name)
    pid = managed_pid(runtime, name)
    if pid is not None:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        for _ in range(30):
            if managed_pid(runtime, name) is None:
                break
            time.sleep(0.2)
        else:
            raise RuntimeError(f"{name} is still running with PID {pid}")
    (runtime / f"{name}.pid").unlink(missing_ok=True)


def stop_daemons(runtime, names):
    failures = []
    for name in names:
        try:
            stop_daemon(runtime, name)
        except Exception as exc:
            if not is_windows():
                raise
            # A single failed stop must not prevent a safe attempt to stop
            # another independently owned daemon.
            failures.append(f"{name}: {exc}")
    if failures:
        raise RuntimeError("Incomplete HDFS shutdown:\n" + "\n".join(failures))


def start_daemons(runtime):
    if not (runtime / "jars" / "hadoop-hdfs-3.5.0.jar").is_file() or not (runtime / "conf/webapps/hdfs").is_dir():
        raise SystemExit("Install the Hadoop dependencies with deployment.hdfs install first.")
    if is_windows():
        windows_psutil()  # Fail before launching a daemon if identity checks are unavailable.
        existing = {}
        for name in DAEMONS:
            existing[name] = managed_pid(runtime, name)
            if existing[name] is None and (runtime / f"{name}.pid").is_file():
                raise RuntimeError(f"{name}: stale process record requires investigation before restart")
        if any(existing.values()) and not (runtime / "name" / "current" / "VERSION").is_file():
            raise RuntimeError("HDFS daemon is already running but the namespace VERSION file is missing")
    conf = configure(runtime)
    namenode = java_command(runtime, conf, DAEMONS["namenode"])
    if not (runtime / "name" / "current" / "VERSION").is_file():
        subprocess.run([*namenode, "-format", "-nonInteractive"], check=True)

    started = []
    try:
        for name, main_class in DAEMONS.items():
            if managed_pid(runtime, name) is not None:
                continue
            if is_windows() and (runtime / f"{name}.pid").is_file():
                raise RuntimeError(f"{name}: stale process record requires investigation before restart")
            control = DaemonControl.create(runtime, name) if is_windows() else None
            lifecycle = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
                if control is not None else {"start_new_session": True}
            )
            with (runtime / f"{name}.log").open("ab") as log:
                daemon = subprocess.Popen(java_command(runtime, conf, main_class, control),
                                          stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT, **lifecycle)
            if control is not None:
                try:
                    write_windows_record(runtime, name, daemon.pid, control)
                except Exception:
                    # Retained handle belongs to this specific launch.
                    if daemon.poll() is None:
                        daemon.kill()
                    daemon.wait()
                    raise
            else:
                (runtime / f"{name}.pid").write_text(str(daemon.pid), encoding="utf-8")
            started.append(name)

        admin = java_command(runtime, conf, "org.apache.hadoop.hdfs.tools.DFSAdmin")
        last_report = ""
        for _ in range(20):
            report = subprocess.run([*admin, "-report"], capture_output=True, text=True,
                                    check=False, timeout=10)
            last_report = report.stdout + report.stderr
            if report.returncode == 0 and "Live datanodes (1):" in report.stdout:
                print(f"HDFS is ready at {HDFS_URI}; one live DataNode")
                return
            time.sleep(0.5)
        raise RuntimeError(f"HDFS did not report one live DataNode. Logs: {runtime}\n{last_report}")
    except (Exception, KeyboardInterrupt):
        stop_daemons(runtime, reversed(started))
        raise


def maven_command(executable, fixed_args):
    """Run known Maven arguments; Windows batch launch gets strict cmd quoting."""
    if not is_windows():
        return [executable, *fixed_args]
    resolved = which(executable)
    if not resolved:
        raise FileNotFoundError(f"Cannot locate Maven '{executable}' on PATH")
    if Path(resolved).suffix.lower() not in {".cmd", ".bat"}:
        return [resolved, *fixed_args]
    # Python's list2cmdline escaping is for C argv, not the cmd.exe batch parser.
    # Restrict shell metacharacters and provide a raw, quoted batch command
    # with no user-provided switches or command fragments.
    comspec = os.environ.get("COMSPEC") or str(
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "cmd.exe"
    )
    if Path(comspec).name.lower() != "cmd.exe" or not Path(comspec).is_file():
        raise RuntimeError("Windows cmd.exe not found; cannot invoke Maven batch launcher")
    forbidden = set('%!^&|<>"\r\n\0')
    if any(forbidden.intersection(part) for part in [comspec, resolved, *fixed_args]):
        raise ValueError("Maven batch invocation cannot safely handle shell metacharacters in paths")
    quoted = " ".join(f'"{part}"' for part in [resolved, *fixed_args])
    return f'"{comspec}" /d /s /v:off /c "{quoted}"'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "start", "status", "stop"))
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime" / "hdfs")
    parser.add_argument("--maven", default="mvn", help="Path to the Maven executable")
    parser.add_argument("--hadoop-home", type=Path,
                        help="Unpacked Hadoop 3.5.0 binary distribution, or set HADOOP_HOME")
    args = parser.parse_args()
    runtime = args.runtime.expanduser().resolve()
    if is_windows() and args.action in {"start", "status"}:
        if args.hadoop_home:
            os.environ["HADOOP_HOME"] = str(args.hadoop_home.expanduser().resolve())
        native_bin = windows_hadoop_bin()
        os.environ["PATH"] = str(native_bin) + os.pathsep + os.environ.get("PATH", "")

    if args.action == "install":
        hadoop_home = args.hadoop_home or os.environ.get("HADOOP_HOME")
        if not hadoop_home:
            parser.error("install needs --hadoop-home or HADOOP_HOME for the official web assets")
        webapps = Path(hadoop_home).expanduser().resolve() / "share/hadoop/hdfs/webapps"
        if not all((webapps / name).is_dir() for name in ("hdfs", "datanode", "static")):
            parser.error(f"HDFS web assets are missing under {webapps}")
        destination = configure(runtime) / "webapps"
        if destination.is_symlink() and destination.resolve() != webapps:
            parser.error(f"{destination} already points to a different Hadoop distribution")
        if not destination.is_dir():
            if is_windows():
                # Native Windows does not necessarily grant symlink privileges.
                copytree(webapps, destination)
            else:
                destination.symlink_to(webapps, target_is_directory=True)
        subprocess.run(maven_command(args.maven, [
            "--batch-mode", "--no-transfer-progress",
            "--file", str(ROOT / "deployment/config/hdfs-pom.xml"),
            f"-Dmaven.repo.local={runtime / 'maven-cache'}",
            f"-DoutputDirectory={runtime / 'jars'}", "dependency:copy-dependencies",
        ]), check=True)
    elif args.action == "start":
        start_daemons(runtime)
    elif args.action == "status":
        admin = java_command(runtime, runtime / "conf", "org.apache.hadoop.hdfs.tools.DFSAdmin")
        subprocess.run([*admin, "-report"], check=True, timeout=15)
    else:
        stop_daemons(runtime, reversed(DAEMONS))


if __name__ == "__main__":
    main()
