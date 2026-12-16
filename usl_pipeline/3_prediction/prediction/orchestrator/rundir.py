"""A request's working directory on Torch scratch, and its progress markers.

`<root>/runs/<area>/<request_id>/` holds manifest.json, state.json, fatal.json,
prep.json, model/, rain/<N>.npy, inputs/<chunk>.npy (or <chunk>.empty),
out/<N>/<chunk>.tif, out/<N>/done.json, mosaic/<N>.tif and logs/.
"""

import dataclasses
import json
import os
import pathlib
import shutil
import tempfile
from typing import Any

from usl_lib.prediction import manifest


def atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    """Writes a file so readers see either nothing or the whole file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_write_json(path: pathlib.Path, doc: Any) -> None:
    """Writes JSON atomically."""
    atomic_write_bytes(path, json.dumps(doc, indent=1, sort_keys=True).encode())


@dataclasses.dataclass(frozen=True)
class Plan:
    prep: bool
    scenarios: tuple[int, ...]


class RunDir:
    def __init__(self, path: pathlib.Path) -> None:
        """Wraps an existing or future run directory."""
        self.path = pathlib.Path(path)

    @classmethod
    def for_request(cls, root: pathlib.Path, area: str, request_id: str) -> "RunDir":
        """The run directory of a request under the runner root."""
        return cls(pathlib.Path(root) / "runs" / area / request_id)

    @property
    def manifest_path(self) -> pathlib.Path:
        """The request's manifest."""
        return self.path / "manifest.json"

    @property
    def state_path(self) -> pathlib.Path:
        """Claim details plus submission attempts."""
        return self.path / "state.json"

    @property
    def fatal_path(self) -> pathlib.Path:
        """Written when retrying can't help."""
        return self.path / "fatal.json"

    @property
    def prep_path(self) -> pathlib.Path:
        """Written last by the prep job."""
        return self.path / "prep.json"

    @property
    def model_dir(self) -> pathlib.Path:
        """The SavedModel."""
        return self.path / "model"

    @property
    def rain_dir(self) -> pathlib.Path:
        """Rainfall vectors, `<N>.npy`."""
        return self.path / "rain"

    @property
    def inputs_dir(self) -> pathlib.Path:
        """12-channel model inputs, `<chunk>.npy`, or `<chunk>.empty`."""
        return self.path / "inputs"

    @property
    def mosaic_dir(self) -> pathlib.Path:
        """WGS84 mosaics, `<N>.tif`."""
        return self.path / "mosaic"

    @property
    def logs_dir(self) -> pathlib.Path:
        """Slurm logs."""
        return self.path / "logs"

    def out_dir(self, scenario: int) -> pathlib.Path:
        """Per-chunk final depth TIFs of one scenario."""
        return self.path / "out" / str(scenario)

    def done_path(self, scenario: int) -> pathlib.Path:
        """Written last by a scenario's prediction task."""
        return self.out_dir(scenario) / "done.json"

    def ensure(self, manifest_json: str, state: dict) -> None:
        """Creates the directory, the manifest and the state if missing."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            atomic_write_bytes(self.manifest_path, manifest_json.encode())
        if not self.state_path.exists():
            atomic_write_json(self.state_path, state)

    def manifest(self) -> manifest.Manifest:
        """The request's manifest."""
        return manifest.Manifest.from_json(self.manifest_path.read_text())

    def load_state(self) -> dict:
        """The run's state document."""
        return json.loads(self.state_path.read_text())

    def save_state(self, state: dict) -> None:
        """Replaces the run's state document."""
        atomic_write_json(self.state_path, state)

    def write_fatal(self, reason: str) -> None:
        """Marks the run as failed for good."""
        atomic_write_json(self.fatal_path, {"reason": reason})

    def fatal_reason(self) -> str | None:
        """Why the run failed for good, if it did."""
        if not self.fatal_path.exists():
            return None
        return json.loads(self.fatal_path.read_text()).get("reason", "unknown")

    def missing_work(self) -> Plan:
        """The steps still to run before publishing."""
        return Plan(
            prep=not self.prep_path.exists(),
            scenarios=tuple(
                i
                for i in range(1, manifest.SCENARIO_COUNT + 1)
                if not self.done_path(i).exists()
            ),
        )

    def clean(self) -> None:
        """Deletes everything but the state, markers and logs."""
        for name in ("model", "rain", "inputs", "out", "mosaic"):
            shutil.rmtree(self.path / name, ignore_errors=True)
