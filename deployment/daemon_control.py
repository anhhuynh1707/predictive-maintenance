"""Local stop-control files for project-owned Windows JVM processes."""

from dataclasses import dataclass
from pathlib import Path
import re
from uuid import uuid4


HELPER = Path(__file__).with_name("WindowsDaemon.java").resolve()
MAIN_CLASSES = frozenset({
    "org.apache.hadoop.hdfs.server.namenode.NameNode",
    "org.apache.hadoop.hdfs.server.datanode.DataNode",
    "org.apache.spark.deploy.master.Master",
    "org.apache.spark.deploy.worker.Worker",
})


@dataclass(frozen=True)
class DaemonControl:
    directory: Path
    name: str
    token: str

    @classmethod
    def create(cls, directory: Path, name: str):
        return cls(directory, name, uuid4().hex)

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.name) or not re.fullmatch(r"[0-9a-f]{32}", self.token):
            raise ValueError("Invalid daemon control identifier")

    @property
    def stop(self) -> Path:
        return self.directory / f".{self.name}-{self.token}.stop"

    @property
    def ack(self) -> Path:
        return self.directory / f".{self.name}-{self.token}.ack"

    def args(self, main_class: str, *args: str) -> list[str]:
        if main_class not in MAIN_CLASSES:
            raise ValueError(f"Unsupported daemon class: {main_class}")
        return [str(HELPER), main_class, str(self.stop), str(self.ack), self.token, *args]

    def request(self) -> None:
        # The watcher only acts on a complete matching token. Exclusive
        # creation never overwrites an unrelated stop request; a retry of
        # our own matching request is harmless.
        try:
            with self.stop.open("x", encoding="ascii") as out:
                out.write(self.token)
        except FileExistsError:
            if self.stop.read_text(encoding="ascii") != self.token:
                raise RuntimeError(f"Unexpected existing stop request: {self.stop}")

    def acknowledged(self) -> bool:
        return self.ack.is_file() and self.ack.read_text(encoding="ascii") == self.token

    def cleanup(self) -> None:
        self.stop.unlink(missing_ok=True)
        self.ack.unlink(missing_ok=True)
