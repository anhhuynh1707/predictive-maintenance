"""Native Windows daemon contracts, plus a socket-free real JVM shutdown check."""

import json
import os
from pathlib import Path
import subprocess
import time
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock
from xml.etree.ElementTree import parse

import pytest

from deployment import hdfs, standalone
from deployment.daemon_control import DaemonControl
from deployment.platform_utils import java_executable


MASTER = "org.apache.spark.deploy.master.Master"


def test_control_files_exclusive_idempotent_and_cleanup(tmp_path):
    control = DaemonControl.create(tmp_path, "worker-1")
    assert control.stop != DaemonControl.create(tmp_path, "worker-1").stop
    args = control.args(MASTER, "--port", "17077")
    assert args[1:] == [MASTER, str(control.stop), str(control.ack), control.token, "--port", "17077"]
    control.request()
    control.request()  # A retry must not overwrite another request.
    assert control.stop.read_text() == control.token
    assert not control.acknowledged()
    control.ack.write_text("wrong token")
    assert not control.acknowledged()
    control.ack.write_text(control.token)
    assert control.acknowledged()
    control.cleanup()
    assert not control.stop.exists() and not control.ack.exists()


def test_control_rejects_unrelated_request_or_main(tmp_path):
    control = DaemonControl.create(tmp_path, "namenode")
    control.stop.write_text("unrelated data")
    with pytest.raises(RuntimeError, match="Unexpected existing"):
        control.request()
    assert control.stop.read_text() == "unrelated data"
    with pytest.raises(ValueError, match="Unsupported daemon"):
        control.args("other.Class")
    with pytest.raises(ValueError, match="Invalid daemon"):
        DaemonControl(tmp_path, "../unsafe", control.token)


def test_windows_spark_launcher_preserves_flags_and_native_paths(tmp_path, monkeypatch):
    java = r"C:\Program Files\Java\bin\java.exe"
    control = DaemonControl.create(tmp_path, "worker")
    args = ["--work-dir", r"C:\Data folder\worker-1", "spark://127.0.0.1:17077"]
    jvm_args = ["-cp", r"C:\Spark folder\jars\*", "-Xmx256m", "--add-opens=java.base/java.lang=ALL-UNNAMED"]
    output = b"\0\r\n" + b"\0".join(x.encode("utf-8") for x in [java, *jvm_args, MASTER, *args]) + b"\0"
    monkeypatch.setattr(standalone, "java_executable", lambda env: java)

    def launch(command, **kwargs):
        assert command[0] == java
        assert kwargs["env"]["SHELL"] == "argv-output-only"
        assert kwargs["env"]["SPARK_DAEMON_MEMORY"] == "256m"
        assert kwargs["env"]["SPARK_HOME"] == str(tmp_path)
        assert kwargs["env"]["SPARK_SCALA_VERSION"] == "2.13"
        assert kwargs["timeout"] == 30
        assert kwargs["check"] and kwargs["capture_output"]
        assert command[-len(args):] == args
        return subprocess.CompletedProcess(command, 0, output, b"")

    monkeypatch.setattr(standalone.subprocess, "run", launch)
    assert standalone.windows_daemon_command(
        tmp_path, MASTER, args, {"SPARK_DAEMON_MEMORY": "256m"}, control
    ) == [java, *jvm_args, *control.args(MASTER, *args)]


@pytest.mark.parametrize("output", [
    b"java.exe -Xmx256m SomeCommand\r\n",
    b"\0\njava.exe\0different.Class\0",
    b"\0\ncmd.exe\0org.apache.spark.deploy.master.Master\0",
    b"\0\njava.exe\0org.apache.spark.deploy.master.Master\0unexpected-arg\0",
])
def test_windows_spark_launcher_rejects_invalid_argv(tmp_path, monkeypatch, output):
    monkeypatch.setattr(standalone, "java_executable", lambda env: "java.exe")
    monkeypatch.setattr(standalone.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=output))
    with pytest.raises(RuntimeError):
        standalone.windows_daemon_command(tmp_path, MASTER, [], {}, DaemonControl.create(tmp_path, "master"))


def test_windows_spark_daemon_isolates_console_group(tmp_path, monkeypatch):
    control = DaemonControl.create(tmp_path, "master")
    process = Mock()
    process.poll.return_value = None

    def wait(timeout):
        assert timeout == 20
        assert control.stop.read_text() == control.token
        control.ack.write_text(control.token)
        return 0

    process.wait.side_effect = wait
    popen = Mock(return_value=process)
    monkeypatch.setattr(standalone.subprocess, "Popen", popen)
    monkeypatch.setattr(standalone.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    with ExitStack() as stack:
        standalone.start_daemon(stack, ["java.exe"], tmp_path / "master.log", {}, control)
    assert popen.call_args.kwargs["creationflags"] == 512
    assert popen.call_args.kwargs["stdin"] == subprocess.DEVNULL
    assert not control.stop.exists()
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


def test_windows_spark_daemon_timeout_reports_failure(tmp_path):
    control = DaemonControl.create(tmp_path, "worker")
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("java", 20), -1]
    with pytest.raises(subprocess.TimeoutExpired):
        standalone.stop_process(process, control)
    process.kill.assert_called_once()
    assert control.stop.is_file()


def test_windows_spark_daemon_unexpected_exit_reports_failure(tmp_path):
    process = Mock()
    process.poll.return_value = 0
    with pytest.raises(RuntimeError, match="exited before"):
        standalone.stop_process(process, DaemonControl.create(tmp_path, "worker"))
    process.kill.assert_not_called()


@pytest.fixture
def owned_process(tmp_path, monkeypatch):
    control = DaemonControl.create(tmp_path, "namenode")
    pidfile = tmp_path / "namenode.pid"
    pidfile.write_text(json.dumps({"pid": 1234, "created": 24.5, "token": control.token}))
    process = Mock(pid=1234)
    process.create_time.return_value = 24.5
    process.is_running.return_value = True
    process.cmdline.return_value = [
        "java.exe", f"-Dpredictive.maintenance.hdfs.runtime={tmp_path}",
        *control.args(hdfs.DAEMONS["namenode"]),
    ]
    process.wait.return_value = 0

    class NoSuchProcess(Exception):
        pass

    class AccessDenied(Exception):
        pass

    class TimeoutExpired(Exception):
        pass

    psutil = SimpleNamespace(
        Process=Mock(return_value=process), NoSuchProcess=NoSuchProcess,
        AccessDenied=AccessDenied, TimeoutExpired=TimeoutExpired,
    )
    monkeypatch.setattr(hdfs, "windows_psutil", lambda: psutil)
    return control, pidfile, process, psutil


def test_hdfs_managed_record_identity_and_shutdown(tmp_path, owned_process):
    control, pidfile, process, _ = owned_process
    assert hdfs.managed_windows_daemon(tmp_path, "namenode") == (process, control)

    def wait(timeout):
        assert timeout == 45
        assert control.stop.read_text() == control.token
        control.ack.write_text(control.token)
        return 0

    process.wait.side_effect = wait
    hdfs.stop_windows_daemon(tmp_path, "namenode")
    assert not pidfile.exists() and not control.stop.exists() and not control.ack.exists()
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


@pytest.mark.parametrize("identity", ["reused", "missing", "different", "denied", "malformed"])
def test_hdfs_refuses_unowned_or_stale_pid(tmp_path, owned_process, identity):
    control, pidfile, process, psutil = owned_process
    if identity == "reused":
        process.create_time.return_value += 1
    elif identity == "missing":
        psutil.Process.side_effect = psutil.NoSuchProcess()
    elif identity == "different":
        process.cmdline.return_value[-1] = "fake-token"
    elif identity == "denied":
        process.cmdline.side_effect = psutil.AccessDenied()
    else:
        pidfile.write_text("not JSON")
    with pytest.raises(RuntimeError):
        hdfs.stop_windows_daemon(tmp_path, "namenode")
    assert pidfile.exists() and not control.stop.exists()
    process.wait.assert_not_called()
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


def test_hdfs_unacknowledged_exit_is_failure(tmp_path, owned_process):
    control, pidfile, process, _ = owned_process
    with pytest.raises(RuntimeError, match="shutdown not confirmed"):
        hdfs.stop_windows_daemon(tmp_path, "namenode")
    assert pidfile.exists() and control.stop.exists()
    process.kill.assert_not_called()


def test_hdfs_timeout_never_force_kills_pid(tmp_path, owned_process):
    control, pidfile, process, psutil = owned_process
    process.wait.side_effect = psutil.TimeoutExpired()
    with pytest.raises(RuntimeError, match="no forced termination attempted"):
        hdfs.stop_windows_daemon(tmp_path, "namenode")
    assert pidfile.exists() and control.stop.exists()
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


def test_hdfs_record_never_overwritten(tmp_path, owned_process):
    control, pidfile, _, _ = owned_process
    record = pidfile.read_text()
    with pytest.raises(FileExistsError):
        hdfs.write_windows_record(tmp_path, "namenode", 1234, DaemonControl.create(tmp_path, "namenode"))
    assert pidfile.read_text() == record
    pidfile.unlink()
    hdfs.write_windows_record(tmp_path, "namenode", 1234, control)
    assert json.loads(pidfile.read_text()) == {"pid": 1234, "created": 24.5, "token": control.token}


def test_hdfs_shutdown_attempts_every_owned_daemon(tmp_path, monkeypatch):
    stop = Mock(side_effect=[RuntimeError("first failed"), None])
    monkeypatch.setattr(hdfs, "is_windows", lambda: True)
    monkeypatch.setattr(hdfs, "stop_daemon", stop)
    with pytest.raises(RuntimeError, match="first failed"):
        hdfs.stop_daemons(tmp_path, ["datanode", "namenode"])
    assert [call.args[1] for call in stop.call_args_list] == ["datanode", "namenode"]


def test_windows_hadoop_requires_matching_native_files(tmp_path, monkeypatch):
    monkeypatch.setenv("HADOOP_HOME", str(tmp_path))
    (tmp_path / "bin").mkdir()
    with pytest.raises(RuntimeError, match="matching"):
        hdfs.windows_hadoop_bin()
    (tmp_path / "bin" / "winutils.exe").touch()
    (tmp_path / "bin" / "hadoop.dll").touch()
    assert hdfs.windows_hadoop_bin() == tmp_path.resolve() / "bin"


def test_hdfs_native_jvm_options_and_uri_storage(tmp_path, monkeypatch):
    runtime = tmp_path / "project data"
    conf = hdfs.configure(runtime)
    settings = {node.findtext("name"): node.findtext("value") for node in parse(conf / "hdfs-site.xml").getroot()}
    assert settings["dfs.namenode.name.dir"] == (runtime / "name").as_uri()
    assert settings["dfs.datanode.data.dir"] == (runtime / "data").as_uri()
    native_bin = tmp_path / "Hadoop folder" / "bin"
    monkeypatch.setattr(hdfs, "is_windows", lambda: True)
    monkeypatch.setattr(hdfs, "windows_hadoop_bin", lambda: native_bin)
    monkeypatch.setattr(hdfs, "java_executable", lambda: "java.exe")
    control = DaemonControl.create(runtime, "namenode")
    command = hdfs.java_command(runtime, conf, hdfs.DAEMONS["namenode"], control)
    assert command[:4] == ["java.exe", "-Xmx384m", f"-Dhadoop.home.dir={native_bin.parent}", f"-Djava.library.path={native_bin}"]
    assert command[-5:] == control.args(hdfs.DAEMONS["namenode"])
    assert command[command.index("-cp") + 1] == os.pathsep.join((str(conf), str(runtime / "jars" / "*")))
    monkeypatch.setattr(hdfs, "is_windows", lambda: False)
    assert all(not arg.startswith(("-Dhadoop.home.dir=", "-Djava.library.path="))
               for arg in hdfs.java_command(runtime, conf, hdfs.DAEMONS["namenode"]))


def test_windows_maven_batch_paths_and_metacharacters(tmp_path, monkeypatch):
    cmd = tmp_path / "cmd.exe"
    maven = tmp_path / "Maven folder" / "mvn.cmd"
    maven.parent.mkdir()
    cmd.touch()
    maven.touch()
    monkeypatch.setattr(hdfs, "is_windows", lambda: True)
    monkeypatch.setattr(hdfs, "which", lambda _: str(maven))
    monkeypatch.setenv("COMSPEC", str(cmd))
    arguments = ["--file", str(tmp_path / "Project folder" / "pom.xml"), "dependency:copy-dependencies"]
    result = hdfs.maven_command("mvn", arguments)
    assert result.startswith(f'"{cmd}" /d /s /v:off /c ""{maven}" ')
    assert result.endswith('"dependency:copy-dependencies""')
    assert f'"{arguments[1]}"' in result
    with pytest.raises(ValueError, match="metacharacters"):
        hdfs.maven_command("mvn", ["-DoutputDirectory=C:/%TEMP%/jars"])
    # The original POSIX direct-executable mode retains argv.
    monkeypatch.setattr(hdfs, "is_windows", lambda: False)
    assert hdfs.maven_command("mvn", arguments) == ["mvn", *arguments]


def test_real_jvm_managed_stop_runs_shutdown_hook(tmp_path):
    """Run the production Java helper against a controlled, no-network daemon."""
    java = java_executable()
    javac = str(Path(java).with_name("javac.exe" if os.name == "nt" else "javac"))
    work = tmp_path / "Java daemon path"
    work.mkdir()
    source = work / "Master.java"
    source.write_text(
        """
package org.apache.spark.deploy.master;
import java.nio.file.Files;
import java.nio.file.Path;
public final class Master {
    public static void main(String[] args) throws Exception {
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            try { Files.writeString(Path.of(args[1]), "hook ran"); }
            catch(Exception ex) { throw new RuntimeException(ex); }
        }));
        Files.writeString(Path.of(args[0]), "ready");
        while(true) { Thread.sleep(100); }
    }
}
""", encoding="utf-8",
    )
    classes = work / "classes"
    classes.mkdir()
    subprocess.run([javac, "-d", str(classes), str(source)], check=True, capture_output=True, timeout=30)
    ready, hook = work / "ready", work / "hook"
    control = DaemonControl.create(work, "master")
    process = subprocess.Popen(
        [java, "-cp", str(classes), *control.args(MASTER, str(ready), str(hook))],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 20
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert ready.exists(), "JVM test daemon did not become ready"
        standalone.stop_process(process, control)
        assert process.returncode == 0
        assert hook.read_text() == "hook ran"
        assert not control.stop.exists() and not control.ack.exists()
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)
