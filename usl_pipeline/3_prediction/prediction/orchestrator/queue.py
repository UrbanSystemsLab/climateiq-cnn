"""The request queue bucket: request state, claims, final states, lease and models.

A request's state is which of its create-only objects exist:
`manifest.json` (queued), `claim.json` (active), `final.json` (done).
"""

import dataclasses
import datetime
import hashlib
import json
import pathlib
import re

from usl_lib.prediction import manifest
from prediction.orchestrator import store as store_lib

PUBLISHED = "published"
FAILED = "failed"
SUPERSEDED = "superseded"
CANCELLED = "cancelled"
FINAL_STATES = (PUBLISHED, FAILED, SUPERSEDED, CANCELLED)

HEARTBEAT = "heartbeat.json"
LEASE = "poller.lock"
MODEL_JSON = "model.json"
_MODEL_ID_RE = re.compile(r"^(\d{8})-[a-z0-9-]+-(?:\d|[1-9]\d|100)$")
_TF_GIT_VERSION_RE = re.compile(rb"v\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)*-g[0-9a-f]{6,}")


@dataclasses.dataclass(frozen=True, order=True)
class RequestRef:
    area: str
    request_id: str

    @property
    def prefix(self) -> str:
        """The request's folder in the queue bucket."""
        return manifest.request_prefix(self.area, self.request_id)

    def object(self, name: str) -> str:
        """Returns the name of one of the request's objects."""
        return self.prefix + name

    def __str__(self) -> str:
        """Returns `area/request_id`."""
        return f"{self.area}/{self.request_id}"


@dataclasses.dataclass
class RequestState:
    ref: RequestRef
    manifest: bool = False
    claim: bool = False
    final: bool = False

    @property
    def queued(self) -> bool:
        """Manifest only."""
        return self.manifest and not self.claim and not self.final

    @property
    def active(self) -> bool:
        """Claimed and not finished."""
        return self.claim and not self.final


def now_utc() -> datetime.datetime:
    """The current time, timezone-aware."""
    return datetime.datetime.now(datetime.timezone.utc)


def to_json(doc: dict) -> bytes:
    """Serialises a queue document."""
    return json.dumps(doc, indent=1, sort_keys=True, default=str).encode()


def read_json(store: store_lib.Store, bucket: str, name: str) -> dict:
    """Reads a JSON object. Raises ObjectNotFound."""
    return json.loads(store.read(bucket, name))


def list_requests(
    store: store_lib.Store, bucket: str, area: str | None = None
) -> dict[RequestRef, RequestState]:
    """Lists every request that has a manifest, with one list call."""
    prefix = "requests/" if area is None else f"requests/{area}/"
    states: dict[RequestRef, RequestState] = {}
    for info in store.list(bucket, prefix):
        parts = info.name.split("/")
        if len(parts) != 4:
            continue
        ref = RequestRef(parts[1], parts[2])
        state = states.setdefault(ref, RequestState(ref))
        if parts[3] == manifest.MANIFEST:
            state.manifest = True
        elif parts[3] == manifest.CLAIM:
            state.claim = True
        elif parts[3] == manifest.FINAL:
            state.final = True
    return {ref: s for ref, s in states.items() if s.manifest}


def read_manifest(
    store: store_lib.Store, bucket: str, ref: RequestRef
) -> tuple[manifest.Manifest, str]:
    """Returns the request's manifest and its JSON text."""
    text = store.read(bucket, ref.object(manifest.MANIFEST)).decode()
    return manifest.Manifest.from_json(text), text


def claim(store: store_lib.Store, bucket: str, ref: RequestRef, doc: dict) -> bool:
    """Claims a queued request. Returns False if it was already claimed."""
    return store.create(bucket, ref.object(manifest.CLAIM), to_json(doc))


def read_final(store: store_lib.Store, bucket: str, ref: RequestRef) -> dict | None:
    """Returns the request's final document, or None if it isn't done."""
    try:
        return read_json(store, bucket, ref.object(manifest.FINAL))
    except store_lib.ObjectNotFound:
        return None


def finalize(
    store: store_lib.Store,
    bucket: str,
    ref: RequestRef,
    state: str,
    *,
    by: str,
    reason: str = "",
    extra: dict | None = None,
) -> bool:
    """Ends a request. Returns False if it had already ended."""
    if state not in FINAL_STATES:
        raise ValueError(state)
    doc = {"state": state, "at": now_utc().isoformat(), "by": by, "reason": reason}
    doc.update(extra or {})
    return store.create(bucket, ref.object(manifest.FINAL), to_json(doc))


def newer_request_exists(store: store_lib.Store, bucket: str, ref: RequestRef) -> bool:
    """Whether the area has a request queued after this one."""
    return any(
        other.request_id > ref.request_id
        for other in list_requests(store, bucket, ref.area)
    )


def upload_logs(
    store: store_lib.Store, bucket: str, ref: RequestRef, logs_dir: pathlib.Path
) -> None:
    """Copies the run's Slurm logs to `logs/<area>/<request_id>/`."""
    if not logs_dir.is_dir():
        return
    for path in sorted(logs_dir.iterdir()):
        if path.is_file():
            store.upload(path, bucket, f"logs/{ref.area}/{ref.request_id}/{path.name}")


def job_base(bucket: str, ref: RequestRef) -> str:
    """Slurm job name prefix for a request; unique per queue bucket and request."""
    key = hashlib.sha1(f"{bucket}/{ref}".encode()).hexdigest()[:8]
    return f"ciq-{ref.area}-{key}"


class Lease:
    """A create-only lock object so only one poller pass runs at a time."""

    def __init__(self, store: store_lib.Store, bucket: str, generation: int) -> None:
        """Use `acquire`."""
        self._store = store
        self._bucket = bucket
        self._generation = generation

    @classmethod
    def acquire(
        cls,
        store: store_lib.Store,
        bucket: str,
        owner: str,
        ttl_s: int,
        now: datetime.datetime,
    ) -> "Lease | None":
        """Takes the lease, or a stale one. Returns None if another pass holds it."""
        data = to_json({"owner": owner, "at": now.isoformat()})
        if not store.create(bucket, LEASE, data):
            info = store.stat(bucket, LEASE)
            if info is not None and (now - info.updated).total_seconds() < ttl_s:
                return None
            if info is not None:
                store.delete(bucket, LEASE, generation=info.generation)
            if not store.create(bucket, LEASE, data):
                return None
        info = store.stat(bucket, LEASE)
        return None if info is None else cls(store, bucket, info.generation)

    def release(self) -> None:
        """Gives the lease up."""
        self._store.delete(self._bucket, LEASE, generation=self._generation)


def check_model_id(model_id: str) -> None:
    """Checks `YYYYMMDD-<name>-<0..100>`. Raises ValueError."""
    match = _MODEL_ID_RE.match(model_id)
    if match is None:
        raise ValueError(
            f"Model id {model_id!r} must look like YYYYMMDD-<name>-<0..100>, "
            "with a lowercase name"
        )
    datetime.datetime.strptime(match.group(1), "%Y%m%d")


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tf_git_version(saved_model_pb: pathlib.Path) -> str | None:
    """Best-effort TensorFlow git version string recorded in a saved_model.pb."""
    match = _TF_GIT_VERSION_RE.search(saved_model_pb.read_bytes())
    return match.group(0).decode() if match else None


def publish_model(
    store: store_lib.Store,
    bucket: str,
    model_id: str,
    src_dir: pathlib.Path,
    *,
    source: str,
    created_by: str,
) -> dict:
    """Uploads a SavedModel as `<model_id>/savedmodel/` plus `<model_id>/model.json`.

    Never overwrites: every object is created only if absent.

    Returns:
        The model.json document.
    """
    check_model_id(model_id)
    if not (src_dir / "saved_model.pb").is_file():
        raise ValueError(f"{src_dir} is not a SavedModel directory")
    if store.stat(bucket, f"{model_id}/{MODEL_JSON}") is not None:
        raise ValueError(f"gs://{bucket}/{model_id} already exists")

    files = {}
    for path in sorted(p for p in src_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(src_dir).as_posix()
        files[rel] = {"sha256": _sha256(path), "size": path.stat().st_size}
        name = f"{model_id}/savedmodel/{rel}"
        existing = store.stat(bucket, name)
        if existing is not None and existing.size == files[rel]["size"]:
            continue
        store.upload(path, bucket, name, if_generation_match=0)

    doc = {
        "model_id": model_id,
        "format": "tf-savedmodel",
        "signature": "rollout",
        "files": files,
        "source": source,
        "tf_git_version": tf_git_version(src_dir / "saved_model.pb"),
        "created_at": now_utc().isoformat(),
        "created_by": created_by,
    }
    if not store.create(bucket, f"{model_id}/{MODEL_JSON}", to_json(doc)):
        raise ValueError(f"gs://{bucket}/{model_id}/{MODEL_JSON} already exists")
    return doc


def fetch_model(
    store: store_lib.Store, bucket: str, model_id: str, dest: pathlib.Path
) -> dict:
    """Downloads a model into `dest` and checks every file's sha256.

    Returns:
        The model.json document.

    Raises:
        InputChanged: A file doesn't match model.json.
    """
    doc = read_json(store, bucket, f"{model_id}/{MODEL_JSON}")
    for rel, entry in doc["files"].items():
        path = dest / rel
        if path.is_file() and _sha256(path) == entry["sha256"]:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        store.download(bucket, f"{model_id}/savedmodel/{rel}", path)
        if _sha256(path) != entry["sha256"]:
            raise store_lib.InputChanged(f"Model file {rel} fails its sha256 check")
    return doc
