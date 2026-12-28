"""Run the actual streaming and replay commands from an unpacked submission."""

import argparse
from contextlib import closing
import json
from pathlib import Path, PurePosixPath
import signal
import sqlite3
import subprocess
import sys
import time
from uuid import uuid4
from zipfile import ZipFile


def unpack(archive_path, destination):
    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        paths = [PurePosixPath(name) for name in archive.namelist()]
        assert len(set(paths)) == len(paths)
        roots = {path.parts[0] for path in paths}
        assert roots in ({"predictive-maintenance"}, {"project5"})
        for path in paths:
            assert not path.is_absolute() and len(path.parts) >= 2 and ".." not in path.parts
            assert path.parts[1] not in {"data", "runtime", "checkpoints"}
            assert not set(path.parts) & {"kaggle.json", ".env", ".git"}
        archive.extractall(destination)
    return destination / roots.pop()


def wait_for(predicate, service, log, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and service.poll() is None:
        result = predicate()
        if result:
            return result
        time.sleep(0.3)
    raise RuntimeError(log.read_text(encoding="utf-8"))


def read_counts(database, expected):
    if not database.is_file():
        return None
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as connection:
        counts = connection.execute(
            "SELECT count(*), count(alert_status), count(DISTINCT model_version) FROM predictions"
        ).fetchone()
    return counts if counts[0] >= expected else None


def verify(archive, holdout, workspace, hdfs_root):
    root = unpack(archive, workspace)
    policy_path = root / "artifacts/evaluation/threshold.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    model_root = root / "artifacts/models" / policy["model_version"]
    manifest = model_root / "manifest.json"
    hdfs_run = f"{hdfs_root.rstrip('/')}/unpacked-{uuid4().hex[:12]}"
    input_uri = f"{hdfs_run}/input"
    database = workspace / "unpacked-cli.sqlite"
    log = workspace / "unpacked-cli.log"
    with log.open("w", encoding="utf-8") as output:
        service = subprocess.Popen(
            [sys.executable, "-m", "deployment.stream", "--master", "local[1]", "--trigger", "1 second",
             "--max-files-per-trigger", "3", "--model", str(model_root / "pipeline"), "--manifest", str(manifest),
             "--threshold", str(policy_path), "--input", input_uri,
             "--checkpoint", f"{hdfs_run}/checkpoint", "--database", str(database)],
            cwd=root, stdout=output, stderr=subprocess.STDOUT,
        )
        try:
            wait_for(lambda: " is active " in log.read_text(encoding="utf-8"), service, log, 95)
            subprocess.run(
                [sys.executable, "-m", "deployment.replay", "--master", "local[1]", "--manifest", str(manifest),
                 "--source", str(holdout), "--input", input_uri, "--rows-per-file", "24", "--limit", "96"],
                cwd=root, check=True, timeout=125,
            )
            predictions, alerts, models = wait_for(lambda: read_counts(database, 96), service, log, 100)
            assert predictions == 96 and alerts == 5 and models == 1
        finally:
            service.send_signal(signal.SIGINT)
            try:
                service.wait(timeout=15)
            except subprocess.TimeoutExpired:
                service.terminate()
                service.wait(timeout=10)
    contents = log.read_text(encoding="utf-8")
    assert service.returncode == 0 and "Traceback" not in contents, contents
    print(f"Extracted model {policy['model_version']} scored {predictions} events, raised {alerts} alerts, and shut down cleanly.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--hdfs-root", required=True)
    args = parser.parse_args()
    assert args.hdfs_root.startswith("hdfs://")
    args.workspace.mkdir(parents=True, exist_ok=False)
    verify(args.archive.resolve(), args.holdout.resolve(), args.workspace.resolve(), args.hdfs_root)


if __name__ == "__main__":
    main()
