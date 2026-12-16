"""Object storage used by the runner: GCS, or a local directory for tests and runs."""

import dataclasses
import datetime
import json
import os
import pathlib
import tempfile
import time
import zlib
from typing import Protocol


class ObjectNotFound(Exception):
    pass


class InputChanged(Exception):
    pass


class Conflict(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class ObjectInfo:
    name: str
    generation: int
    crc32c: str
    size: int
    updated: datetime.datetime
    metadata: dict[str, str]


class Store(Protocol):
    def spec(self) -> list[str]:
        """Arguments for `from_spec`, to rebuild the store in another process."""
        ...

    def list(self, bucket: str, prefix: str) -> list[ObjectInfo]:
        """Lists objects whose names start with `prefix`."""
        ...

    def stat(self, bucket: str, name: str) -> ObjectInfo | None:
        """Returns the object's metadata, or None if it doesn't exist."""
        ...

    def read(self, bucket: str, name: str) -> bytes:
        """Returns the object's contents. Raises ObjectNotFound."""
        ...

    def create(self, bucket: str, name: str, data: bytes) -> bool:
        """Writes the object only if it doesn't exist. Returns False if it did."""
        ...

    def write(self, bucket: str, name: str, data: bytes) -> None:
        """Writes or overwrites the object."""
        ...

    def delete(self, bucket: str, name: str, generation: int | None = None) -> bool:
        """Deletes the object (only that generation, if given). False if absent."""
        ...

    def download(
        self, bucket: str, name: str, path: pathlib.Path, crc32c: str | None = None
    ) -> None:
        """Downloads to `path` atomically. Raises InputChanged on a crc32c mismatch."""
        ...

    def upload(
        self,
        path: pathlib.Path,
        bucket: str,
        name: str,
        metadata: dict[str, str] | None = None,
        if_generation_match: int | None = None,
    ) -> ObjectInfo:
        """Uploads a file. Raises Conflict if `if_generation_match` doesn't hold."""
        ...


def from_spec(spec: list[str]) -> Store:
    """Rebuilds a store from `Store.spec()`."""
    if spec[0] == "gcs":
        return GcsStore()
    if spec[0] == "local":
        return LocalStore(pathlib.Path(spec[1]))
    raise ValueError(f"Unknown store {spec}")


def _tmp_path(path: pathlib.Path) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    return pathlib.Path(tmp)


class GcsStore:
    def __init__(self) -> None:
        """Uses application default credentials, with no project."""
        from google.cloud import storage

        self._client = storage.Client(project=None)

    def spec(self) -> list[str]:
        """See Store."""
        return ["gcs"]

    @staticmethod
    def _info(blob) -> ObjectInfo:
        return ObjectInfo(
            name=blob.name,
            generation=int(blob.generation),
            crc32c=blob.crc32c,
            size=int(blob.size or 0),
            updated=blob.updated,
            metadata=dict(blob.metadata or {}),
        )

    def list(self, bucket: str, prefix: str) -> list[ObjectInfo]:
        """See Store."""
        return [self._info(b) for b in self._client.list_blobs(bucket, prefix=prefix)]

    def stat(self, bucket: str, name: str) -> ObjectInfo | None:
        """See Store."""
        blob = self._client.bucket(bucket).get_blob(name)
        return None if blob is None else self._info(blob)

    def read(self, bucket: str, name: str) -> bytes:
        """See Store."""
        from google.api_core import exceptions

        try:
            return self._client.bucket(bucket).blob(name).download_as_bytes()
        except exceptions.NotFound as e:
            raise ObjectNotFound(f"gs://{bucket}/{name}") from e

    def create(self, bucket: str, name: str, data: bytes) -> bool:
        """See Store."""
        from google.api_core import exceptions

        try:
            self._client.bucket(bucket).blob(name).upload_from_string(
                data, content_type="application/json", if_generation_match=0
            )
        except exceptions.PreconditionFailed:
            return False
        return True

    def write(self, bucket: str, name: str, data: bytes) -> None:
        """See Store."""
        self._client.bucket(bucket).blob(name).upload_from_string(
            data, content_type="application/json"
        )

    def delete(self, bucket: str, name: str, generation: int | None = None) -> bool:
        """See Store."""
        from google.api_core import exceptions

        try:
            self._client.bucket(bucket).blob(name).delete(
                if_generation_match=generation
            )
        except (exceptions.NotFound, exceptions.PreconditionFailed):
            return False
        return True

    def download(
        self, bucket: str, name: str, path: pathlib.Path, crc32c: str | None = None
    ) -> None:
        """See Store."""
        blob = self._client.bucket(bucket).get_blob(name)
        if blob is None:
            raise ObjectNotFound(f"gs://{bucket}/{name}")
        if crc32c is not None and blob.crc32c != crc32c:
            raise InputChanged(f"gs://{bucket}/{name} changed since it was queued")
        tmp = _tmp_path(path)
        try:
            blob.download_to_filename(str(tmp), if_generation_match=blob.generation)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def upload(
        self,
        path: pathlib.Path,
        bucket: str,
        name: str,
        metadata: dict[str, str] | None = None,
        if_generation_match: int | None = None,
    ) -> ObjectInfo:
        """See Store."""
        from google.api_core import exceptions

        blob = self._client.bucket(bucket).blob(name)
        blob.metadata = metadata
        try:
            blob.upload_from_filename(
                str(path), if_generation_match=if_generation_match
            )
        except exceptions.PreconditionFailed as e:
            raise Conflict(f"gs://{bucket}/{name}") from e
        return self._info(blob)


class LocalStore:
    """Buckets as directories under `root`; metadata in `root/.meta`."""

    def __init__(self, root: pathlib.Path) -> None:
        """Stores buckets under `root`."""
        self.root = pathlib.Path(root)

    def spec(self) -> list[str]:
        """See Store."""
        return ["local", str(self.root)]

    def _path(self, bucket: str, name: str) -> pathlib.Path:
        return self.root / bucket / name

    def _meta_path(self, bucket: str, name: str) -> pathlib.Path:
        return self.root / ".meta" / bucket / (name + ".json")

    def _info(self, bucket: str, name: str) -> ObjectInfo | None:
        path = self._path(bucket, name)
        if not path.is_file():
            return None
        meta = json.loads(self._meta_path(bucket, name).read_text())
        return ObjectInfo(
            name=name,
            generation=meta["generation"],
            crc32c=meta["crc32c"],
            size=path.stat().st_size,
            updated=datetime.datetime.fromtimestamp(
                meta["generation"] / 1e9, datetime.timezone.utc
            ),
            metadata=meta["metadata"],
        )

    def _commit(
        self, tmp: pathlib.Path, bucket: str, name: str, metadata: dict[str, str]
    ) -> ObjectInfo:
        path = self._path(bucket, name)
        meta = {
            "generation": time.time_ns(),
            "crc32c": f"{zlib.crc32(tmp.read_bytes()):08x}",
            "metadata": metadata,
        }
        meta_path = self._meta_path(bucket, name)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta))
        os.replace(tmp, path)
        info = self._info(bucket, name)
        assert info is not None
        return info

    def list(self, bucket: str, prefix: str) -> list[ObjectInfo]:
        """See Store."""
        base = self.root / bucket
        if not base.is_dir():
            return []
        names = sorted(
            p.relative_to(base).as_posix()
            for p in base.rglob("*")
            if p.is_file() and not p.name.endswith(".tmp")
        )
        infos = [self._info(bucket, n) for n in names if n.startswith(prefix)]
        return [i for i in infos if i is not None]

    def stat(self, bucket: str, name: str) -> ObjectInfo | None:
        """See Store."""
        return self._info(bucket, name)

    def read(self, bucket: str, name: str) -> bytes:
        """See Store."""
        path = self._path(bucket, name)
        if not path.is_file():
            raise ObjectNotFound(f"{bucket}/{name}")
        return path.read_bytes()

    def create(self, bucket: str, name: str, data: bytes) -> bool:
        """See Store."""
        path = self._path(bucket, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            return False
        os.close(fd)
        tmp = _tmp_path(path)
        tmp.write_bytes(data)
        self._commit(tmp, bucket, name, {})
        return True

    def write(self, bucket: str, name: str, data: bytes) -> None:
        """See Store."""
        tmp = _tmp_path(self._path(bucket, name))
        tmp.write_bytes(data)
        self._commit(tmp, bucket, name, {})

    def delete(self, bucket: str, name: str, generation: int | None = None) -> bool:
        """See Store."""
        info = self._info(bucket, name)
        if info is None or (generation is not None and info.generation != generation):
            return False
        self._path(bucket, name).unlink()
        self._meta_path(bucket, name).unlink()
        return True

    def download(
        self, bucket: str, name: str, path: pathlib.Path, crc32c: str | None = None
    ) -> None:
        """See Store."""
        info = self._info(bucket, name)
        if info is None:
            raise ObjectNotFound(f"{bucket}/{name}")
        if crc32c is not None and info.crc32c != crc32c:
            raise InputChanged(f"{bucket}/{name} changed since it was queued")
        tmp = _tmp_path(path)
        tmp.write_bytes(self._path(bucket, name).read_bytes())
        os.replace(tmp, path)

    def upload(
        self,
        path: pathlib.Path,
        bucket: str,
        name: str,
        metadata: dict[str, str] | None = None,
        if_generation_match: int | None = None,
    ) -> ObjectInfo:
        """See Store."""
        existing = self._info(bucket, name)
        if if_generation_match is not None and (
            (existing.generation if existing else 0) != if_generation_match
        ):
            raise Conflict(f"{bucket}/{name}")
        tmp = _tmp_path(self._path(bucket, name))
        tmp.write_bytes(pathlib.Path(path).read_bytes())
        return self._commit(tmp, bucket, name, dict(metadata or {}))
