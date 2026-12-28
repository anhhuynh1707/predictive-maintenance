"""Manage a loopback-only, pseudo-distributed HDFS development instance."""

import argparse
import os
from pathlib import Path
from shutil import copyfile
import signal
import subprocess
import time
from xml.etree.ElementTree import Element, SubElement, tostring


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


def java_command(runtime, conf, main_class):
    java_home = os.environ.get("JAVA_HOME")
    java = str(Path(java_home) / "bin" / "java") if java_home else "java"
    classpath = os.pathsep.join((str(conf), str(runtime / "jars" / "*")))
    return [java, "-Xmx384m", f"-Dpredictive.maintenance.hdfs.runtime={runtime}",
            "-cp", classpath, main_class]


def managed_pid(runtime, name):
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


def start_daemons(runtime):
    if not (runtime / "jars" / "hadoop-hdfs-3.5.0.jar").is_file() or not (runtime / "conf/webapps/hdfs").is_dir():
        raise SystemExit("Install the Hadoop dependencies with deployment.hdfs install first.")
    conf = configure(runtime)
    namenode = java_command(runtime, conf, DAEMONS["namenode"])
    if not (runtime / "name" / "current" / "VERSION").is_file():
        subprocess.run([*namenode, "-format", "-nonInteractive"], check=True)

    started = []
    try:
        for name, main_class in DAEMONS.items():
            if managed_pid(runtime, name) is not None:
                continue
            with (runtime / f"{name}.log").open("ab") as log:
                daemon = subprocess.Popen(java_command(runtime, conf, main_class),
                                          stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True)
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
        for name in reversed(started):
            stop_daemon(runtime, name)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "start", "status", "stop"))
    parser.add_argument("--runtime", type=Path, default=ROOT / "runtime" / "hdfs")
    parser.add_argument("--maven", default="mvn", help="Path to the Maven executable")
    parser.add_argument("--hadoop-home", type=Path,
                        help="Unpacked Hadoop 3.5.0 binary distribution, or set HADOOP_HOME")
    args = parser.parse_args()
    runtime = args.runtime.expanduser().resolve()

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
            destination.symlink_to(webapps, target_is_directory=True)
        subprocess.run([
            args.maven, "--batch-mode", "--no-transfer-progress",
            "--file", str(ROOT / "deployment/config/hdfs-pom.xml"),
            f"-Dmaven.repo.local={runtime / 'maven-cache'}",
            f"-DoutputDirectory={runtime / 'jars'}", "dependency:copy-dependencies",
        ], check=True)
    elif args.action == "start":
        start_daemons(runtime)
    elif args.action == "status":
        admin = java_command(runtime, runtime / "conf", "org.apache.hadoop.hdfs.tools.DFSAdmin")
        subprocess.run([*admin, "-report"], check=True, timeout=15)
    else:
        for name in reversed(DAEMONS):
            stop_daemon(runtime, name)


if __name__ == "__main__":
    main()
