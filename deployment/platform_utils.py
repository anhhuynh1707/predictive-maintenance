"""Platform boundaries shared by native Python, Java and Spark.

Keep filesystem paths used by Python separate from Hadoop Path strings used
at the Spark/JVM boundary. In particular, Windows drive letters must not be
mistaken for URI schemes by URL parsers.
"""

from __future__ import annotations

import ntpath
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
from typing import Mapping, MutableMapping
from urllib.parse import urlsplit


def is_windows() -> bool:
    return os.name == "nt"


def configure_spark_environment(env: MutableMapping[str, str] | None = None) -> None:
    """Select an existing Windows interpreter when PySpark's python3 default is absent.

    Honor an explicitly configured interpreter (including standalone workers).
    Preserve existing POSIX defaults.
    """
    environment = os.environ if env is None else env
    if is_windows():
        environment.setdefault("PYSPARK_PYTHON", sys.executable)


def java_executable(env: Mapping[str, str] | None = None) -> str:
    """Locate the Java launcher, honoring an explicitly selected JAVA_HOME."""
    environment = os.environ if env is None else env
    executable = "java.exe" if is_windows() else "java"
    java_home = environment.get("JAVA_HOME")
    if java_home:
        candidate = Path(java_home) / "bin" / executable
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(
            f"JAVA_HOME does not contain bin/{executable}: {java_home!r}. "
            "Set JAVA_HOME to the JDK 17 installation directory."
        )
    java = shutil.which(executable, path=environment.get("PATH", os.defpath))
    if java:
        return java
    raise FileNotFoundError("Set JAVA_HOME to JDK 17 or put java on PATH")


def validate_java17(executable: str | None = None) -> int:
    """Check the selected launcher reports major version 17."""
    java = executable if executable is not None else java_executable()
    try:
        process = subprocess.run(
            [java, "-version"], check=True, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Unable to check Java version using {java!r}: {exc}") from exc
    output = f"{process.stdout}\n{process.stderr}"
    match = re.search(r'(?m)^(?:java|openjdk)\s+version\s+"(\d+)(?:\.(\d+))?[^"]*"', output)
    if not match:
        raise RuntimeError(f"Could not determine Java version from {java!r}: {output.strip()}")
    major = int(match.group(2)) if match.group(1) == "1" and match.group(2) else int(match.group(1))
    if major != 17:
        raise RuntimeError(f"JDK 17 is required; {java!r} reports Java {major}")
    return major


def _windows_hadoop_path(path: PureWindowsPath) -> str:
    """Represent a complete Windows path in Hadoop's Path(String) syntax.

    Hadoop Path(String) constructs/escapes its own URI. Using pathlib.as_uri()
    here percent-encodes spaces and other characters a second time in Java.
    Return the unescaped Hadoop path form; the JVM generates its URI.
    """
    raw = str(path)
    # Extended-length paths may be returned by native Windows filesystem APIs;
    # normalize the prefix before checking whether the path is a drive or UNC.
    if raw.lower().startswith("\\\\?\\unc\\"):
        path = PureWindowsPath("\\\\" + raw[8:])
    elif raw.startswith("\\\\?\\"):
        path = PureWindowsPath(raw[4:])
    if not path.is_absolute() or str(path).startswith("\\\\.\\"):
        raise ValueError(f"Expected an absolute Windows drive path, got {str(path)!r}")
    posix = path.as_posix()
    if posix.startswith("//"):
        _reject_windows_unc(str(path))
    return "file:///" + posix


def _reject_windows_unc(value: str) -> None:
    # Hadoop's local FileSystem has URI file:/// and rejects a nonempty
    # authority, while its Path normalization does not preserve UNC syntax.
    raise ValueError(
        f"Windows UNC paths and file URI authorities are not supported by Hadoop local storage: {value!r}. "
        "Use an explicit mapped drive-letter path (e.g. Z:/data) or a local drive path (e.g. C:/data)."
    )


def spark_path(path_or_uri: str | Path) -> str:
    """Resolve a native local path or preserve an explicit file/HDFS URI.

    Windows path handling is lexical even when a Windows absolute path is
    supplied on another OS (e.g. in platform contract tests). Relative paths
    resolve on the running OS. Windows local storage rejects UNC and file
    URI authorities. Existing supported URI spellings are never rewritten,
    including Hadoop's qualified file:/... strings used in stream bindings.
    """
    value = str(path_or_uri)
    if re.match(r"^[A-Za-z]:", value) or value.startswith("\\\\") or (
        is_windows() and value.startswith("//")
    ):
        windows_path = PureWindowsPath(value)
        if not windows_path.is_absolute():
            raise ValueError(f"Drive-relative or incomplete UNC path is ambiguous: {value!r}")
        # Normalize redundant separators and .. lexically without accessing a
        # remote UNC host or touching a not-yet-created Windows destination.
        return _windows_hadoop_path(PureWindowsPath(ntpath.normpath(value)))
    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    if scheme not in {"", "file", "hdfs"}:
        raise ValueError(f"Storage requires a local path, file URI, or hdfs URI, got {scheme!r}")
    if scheme:
        if is_windows() and scheme == "file" and (
            parsed.netloc or parsed.path.startswith(("//", "\\\\"))
        ):
            _reject_windows_unc(value)
        return value
    path = Path(value).resolve()
    if os.name == "nt":
        return _windows_hadoop_path(PureWindowsPath(path))
    return str(path)


def spark_child_uri(base: str | Path, child: str) -> str:
    """Append a single child without changing the base scheme or authority."""
    if not child or child in {".", ".."} or "/" in child or "\\" in child:
        raise ValueError(f"Expected a single child path component, got {child!r}")
    root = spark_path(base)
    return root + ("" if root.endswith("/") else "/") + child
