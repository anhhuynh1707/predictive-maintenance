"""Contract tests for platform boundaries; Windows cases are lexical or mocked."""
from pathlib import Path, PureWindowsPath
import subprocess
import sys

import pytest

from deployment import platform_utils as platform


@pytest.mark.parametrize("value, expected", [
    (r"C:\Users\Project Team\machine failure.csv", "file:///C:/Users/Project Team/machine failure.csv"),
    ("D:/data folder/train/../valid", "file:///D:/data folder/valid"),
    ("C:\\", "file:///C:/"),
    (r"C:\Đồ án\data #1%\raw.csv", "file:///C:/Đồ án/data #1%/raw.csv"),
    (r"\\?\C:\Users\test", "file:///C:/Users/test"),
])
def test_windows_absolute_hadoop_paths(value, expected):
    assert platform.spark_path(value) == expected
    assert platform.spark_path(PureWindowsPath(value)) == expected


@pytest.mark.parametrize("value", ["C:relative", "D:", r"\\server", r"\\.\COM1"])
def test_ambiguous_or_device_windows_paths_rejected(value):
    with pytest.raises(ValueError):
        platform.spark_path(value)


@pytest.mark.parametrize("value", [
    r"\\server\share name\result.parquet",
    r"\\?\UNC\server\share\file",
])
def test_windows_unc_paths_rejected_lexically(value):
    for path in (value, PureWindowsPath(value)):
        with pytest.raises(ValueError, match="mapped drive-letter path"):
            platform.spark_path(path)


@pytest.mark.parametrize("value", [
    "//server/share name/file.csv",
    "file://server/share/output",
    "file://localhost/C:/data/output",
    "file:////server/share/output",
])
def test_unc_path_and_file_authority_rejected_in_windows_mode(monkeypatch, value):
    monkeypatch.setattr(platform, "is_windows", lambda: True)
    with pytest.raises(ValueError, match="mapped drive-letter path"):
        platform.spark_path(value)


def test_posix_explicit_file_authority_not_rewritten(monkeypatch):
    monkeypatch.setattr(platform, "is_windows", lambda: False)
    uri = "file://server/share/output"
    assert platform.spark_path(uri) == uri


@pytest.mark.parametrize("value", [
    "hdfs://127.0.0.1:19000/data/output",
    "hdfs:///path with spaces",
    "file:/C:/data/output",
    "file:///C:/data/output",
    "file:///tmp/space%20name",
])
def test_explicit_uris_preserved(value):
    assert platform.spark_path(value) == value


def test_unsupported_uri_rejected():
    with pytest.raises(ValueError, match="Storage requires"):
        platform.spark_path("https://example.com/file")


def test_native_relative_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = (tmp_path / "relative folder" / "input.csv").resolve()
    actual = platform.spark_path(Path("relative folder/input.csv"))
    if platform.is_windows():
        assert actual == "file:///" + target.as_posix()
    else:
        assert actual == str(target)


@pytest.mark.parametrize("base, expected", [
    ("file:/C:/folder", "file:/C:/folder/child"),
    ("file:///C:/", "file:///C:/child"),
    ("hdfs:///dir", "hdfs:///dir/child"),
    ("hdfs://127.0.0.1:19000/", "hdfs://127.0.0.1:19000/child"),
    ("hdfs:///", "hdfs:///child"),
    (r"C:\space dir", "file:///C:/space dir/child"),
])
def test_child_uri_preserves_scheme_authority(base, expected):
    assert platform.spark_child_uri(base, "child") == expected


@pytest.mark.parametrize("child", ["", ".", "..", "nested/child", r"nested\child"])
def test_child_uri_rejects_path_components(child):
    with pytest.raises(ValueError, match="single child"):
        platform.spark_child_uri("hdfs:///data", child)


@pytest.mark.parametrize("windows, executable", [(True, "java.exe"), (False, "java")])
def test_java_home_selects_native_launcher(tmp_path, monkeypatch, windows, executable):
    monkeypatch.setattr(platform, "is_windows", lambda: windows)
    home = tmp_path / "test JDK 17"
    (home / "bin").mkdir(parents=True)
    java = home / "bin" / executable
    java.touch()
    assert platform.java_executable({"JAVA_HOME": str(home)}) == str(java)


def test_invalid_java_home_does_not_silently_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(platform.shutil, "which", lambda *args, **kwargs: "unexpected")
    with pytest.raises(FileNotFoundError, match="JAVA_HOME"):
        platform.java_executable({"JAVA_HOME": str(tmp_path)})


def test_java_path_fallback(monkeypatch):
    monkeypatch.setattr(platform, "is_windows", lambda: True)
    def locate(name, *, path):
        assert name == "java.exe"
        assert path == r"C:\Program Files\Java\jdk-17\bin"
        return r"C:\Program Files\Java\jdk-17\bin\java.exe"
    monkeypatch.setattr(platform.shutil, "which", locate)
    assert platform.java_executable({"PATH": r"C:\Program Files\Java\jdk-17\bin"}).endswith("java.exe")


def test_missing_java(monkeypatch):
    monkeypatch.setattr(platform.shutil, "which", lambda *args, **kwargs: None)
    with pytest.raises(FileNotFoundError, match="JDK 17"):
        platform.java_executable({"PATH": ""})


@pytest.mark.parametrize("stdout, stderr", [
    ('openjdk version "17.0.21" 2026-10-20', ""),
    ("", 'java version "17.0.12" 2024-07-16 LTS'),
])
def test_validate_java17_accepts_version_from_both_streams(monkeypatch, stdout, stderr):
    def run(args, **kwargs):
        assert args == ["fake-java", "-version"]
        assert kwargs["check"] and kwargs["capture_output"]
        return subprocess.CompletedProcess(args, 0, stdout, stderr)
    monkeypatch.setattr(platform.subprocess, "run", run)
    assert platform.validate_java17("fake-java") == 17


@pytest.mark.parametrize("output, message", [
    ('openjdk version "21.0.2"', "reports Java 21"),
    ('java version "1.8.0_392"', "reports Java 8"),
    ("unknown output", "Could not determine Java version"),
])
def test_validate_java17_rejects_invalid_version(monkeypatch, output, message):
    monkeypatch.setattr(platform.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "", output))
    with pytest.raises(RuntimeError, match=message):
        platform.validate_java17("fake-java")


def test_validate_java17_failed_process_has_context(monkeypatch):
    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])
    monkeypatch.setattr(platform.subprocess, "run", failed)
    with pytest.raises(RuntimeError, match="Unable to check Java version"):
        platform.validate_java17("fake-java")


def test_windows_spark_python_uses_current_interpreter_as_default(monkeypatch):
    monkeypatch.setattr(platform, "is_windows", lambda: True)
    env = {}
    platform.configure_spark_environment(env)
    assert env == {"PYSPARK_PYTHON": sys.executable}


@pytest.mark.parametrize("windows", [True, False])
def test_configured_spark_python_override_is_preserved(monkeypatch, windows):
    monkeypatch.setattr(platform, "is_windows", lambda: windows)
    env = {"PYSPARK_PYTHON": "custom-python", "JAVA_HOME": "custom-java"}
    platform.configure_spark_environment(env)
    assert env == {"PYSPARK_PYTHON": "custom-python", "JAVA_HOME": "custom-java"}


def test_posix_spark_environment_is_unchanged(monkeypatch):
    monkeypatch.setattr(platform, "is_windows", lambda: False)
    env = {"JAVA_HOME": "custom-java"}
    platform.configure_spark_environment(env)
    assert env == {"JAVA_HOME": "custom-java"}
