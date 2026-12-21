import datetime
import json
import os

import pytest
import requests
from google.api_core import exceptions
from google.cloud import firestore

from usl_lib.prediction import enqueue
from usl_lib.prediction import manifest
from usl_lib.storage import metastore

_GCP_PROJECT_ID = "integation-test"
AREA = "USA_CA_Watsonville"
FEATURES = "climateiq-study-area-feature-chunks"
QUEUE = "climateiq-prediction-jobs"
REGISTERED = datetime.datetime(2026, 12, 1, 12, 0, tzinfo=datetime.timezone.utc)
LATER = REGISTERED + datetime.timedelta(minutes=5)


@pytest.fixture
def firestore_db():
    """Creates a firestore DB client and clears the test database."""
    try:
        emulator_host = os.environ["FIRESTORE_EMULATOR_HOST"]
    except KeyError:
        raise RuntimeError(
            "To run these tests, you must start a firestore emulator and set the "
            "FIRESTORE_EMULATOR_HOST environmental variable. "
            "See the README file for details."
        )

    requests.delete(
        f"http://{emulator_host}/emulator/v1/projects/{_GCP_PROJECT_ID}/"
        "databases/(default)/documents"
    )

    return firestore.Client(project=_GCP_PROJECT_ID)


class _FakeBlob:
    def __init__(self, bucket, name):
        self.bucket = bucket
        self.name = name

    @property
    def _stored(self):
        return self.bucket.objects.get(self.name)

    @property
    def crc32c(self):
        return self._stored["crc32c"]

    @property
    def updated(self):
        return self._stored["updated"]

    def exists(self):
        return self.name in self.bucket.objects

    def upload_from_string(self, data, content_type=None, if_generation_match=None):
        if if_generation_match == 0 and self.exists():
            raise exceptions.PreconditionFailed("exists")
        self.bucket.objects[self.name] = {
            "data": data,
            "crc32c": "new",
            "updated": LATER,
        }


class _FakeBucket:
    def __init__(self, name):
        self.name = name
        self.objects = {}

    def blob(self, name):
        return _FakeBlob(self, name)

    def get_blob(self, name):
        return _FakeBlob(self, name) if name in self.objects else None


class _FakeStorage:
    def __init__(self):
        self.buckets = {}

    def bucket(self, name):
        return self.buckets.setdefault(name, _FakeBucket(name))

    def list_blobs(self, bucket, prefix=""):
        b = self.bucket(bucket)
        return [b.blob(n) for n in sorted(b.objects) if n.startswith(prefix)]

    def put(self, bucket, name, crc32c="crc", updated=LATER):
        self.bucket(bucket).objects[name] = {"crc32c": crc32c, "updated": updated}


def register(db, gcs, area=AREA, state=metastore.StudyAreaState.RESCALING_DONE):
    metastore.StudyArea(
        name=area,
        col_count=1500,
        row_count=900,
        x_ll_corner=600000.0,
        y_ll_corner=4080000.0,
        cell_size=2.0,
        crs="EPSG:32610",
        state=state,
        elevation_min=-1.0,
        elevation_max=90.0,
        chunk_size=1000,
        chunk_x_count=2,
        chunk_y_count=1,
        registration_id="1733054400000001",
        registered_at=REGISTERED,
    ).set(db)
    for x in range(2):
        name = f"{area}/scaled_chunk_{x}_0.npy"
        gcs.put(FEATURES, name, crc32c=f"c{x}")
        metastore.StudyAreaSpatialChunk(
            id_=f"chunk_{x}_0",
            state=metastore.StudyAreaChunkState.FEATURE_MATRIX_READY,
            feature_matrix_path=f"gs://{FEATURES}/{name}",
            x_index=x,
            y_index=0,
            x_ll_corner=600000.0 + 2000 * x,
            y_ll_corner=4079200.0,
        ).merge(db, area)


def add_configs(db, gcs, area=AREA, count=9, updated=LATER):
    group = manifest.config_group(area)
    for i in range(1, count + 1):
        vector = f"rainfall/{group}/Rainfall_Data_{i}.npy"
        gcs.put(FEATURES, vector, crc32c=f"r{i}", updated=updated)
        metastore.FloodScenarioConfig(
            name=manifest.config_name(group, i),
            gcs_uri=f"gs://cfg/{group}/Rainfall_Data_{i}.txt",
            as_vector_gcs_uri=f"gs://{FEATURES}/{vector}",
            parent_config_name=group,
            rainfall_duration=13,
        ).set(db)


@pytest.fixture
def gcs():
    return _FakeStorage()


@pytest.fixture
def auto(monkeypatch):
    monkeypatch.delenv(enqueue.AUTO_ENQUEUE_ENV, raising=False)


def queued(gcs):
    return {
        name: json.loads(obj["data"]) for name, obj in gcs.bucket(QUEUE).objects.items()
    }


def test_enqueues_once(firestore_db, gcs, auto):
    register(firestore_db, gcs)
    add_configs(firestore_db, gcs)

    rid = enqueue.maybe_enqueue(firestore_db, gcs, AREA, created_by="test")
    again = enqueue.maybe_enqueue(firestore_db, gcs, AREA, created_by="test")

    assert rid == "20261201T120000Z-g1733054400000001"
    assert again is None
    objects = queued(gcs)
    assert list(objects) == [f"requests/{AREA}/{rid}/manifest.json"]
    m = manifest.Manifest.from_json(json.dumps(next(iter(objects.values()))))
    m.validate(QUEUE)
    assert [c.name for c in m.chunks] == ["chunk_0_0", "chunk_1_0"]
    assert [c.crc32c for c in m.chunks] == ["c0", "c1"]
    assert [s.crc32c for s in m.scenarios] == [f"r{i}" for i in range(1, 10)]
    assert m.output_bucket == "climateiq-predictions"
    assert (m.elevation_min, m.elevation_max) == (-1.0, 90.0)
    assert m.created_by == "test"


def test_gate_off(firestore_db, gcs, monkeypatch):
    monkeypatch.setenv(enqueue.AUTO_ENQUEUE_ENV, "false")
    register(firestore_db, gcs)
    add_configs(firestore_db, gcs)

    assert enqueue.maybe_enqueue(firestore_db, gcs, AREA, created_by="t") is None
    assert queued(gcs) == {}


@pytest.mark.parametrize(
    "setup",
    [
        lambda db, gcs: register(db, gcs, state=metastore.StudyAreaState.INIT),
        lambda db, gcs: metastore.FloodScenarioConfig.delete(
            db, manifest.config_name(manifest.config_group(AREA), 9)
        ),
        lambda db, gcs: add_configs(
            db, gcs, updated=REGISTERED - datetime.timedelta(days=1)
        ),
        lambda db, gcs: gcs.bucket(FEATURES).objects.pop(
            f"{AREA}/scaled_chunk_1_0.npy"
        ),
        lambda db, gcs: metastore.StudyAreaSpatialChunk.get_ref(
            db, AREA, "chunk_1_0"
        ).update({"state": "feature-matrix-processing"}),
        lambda db, gcs: metastore.StudyAreaSpatialChunk.get_ref(
            db, AREA, "chunk_1_0"
        ).delete(),
        lambda db, gcs: metastore.StudyAreaSpatialChunk.get_ref(
            db, AREA, "chunk_1_0"
        ).update({"y_ll_corner": firestore.DELETE_FIELD}),
    ],
)
def test_not_ready(firestore_db, gcs, auto, setup):
    register(firestore_db, gcs)
    add_configs(firestore_db, gcs)
    setup(firestore_db, gcs)

    assert enqueue.maybe_enqueue(firestore_db, gcs, AREA, created_by="t") is None
    assert queued(gcs) == {}


def test_legacy_area_is_never_auto_queued(firestore_db, gcs, auto):
    register(firestore_db, gcs, area="Chicago_Predictions")

    assert (
        enqueue.maybe_enqueue(firestore_db, gcs, "Chicago_Predictions", created_by="t")
        is None
    )


def test_unregistered_area_is_not_auto_queued(firestore_db, gcs, auto):
    register(firestore_db, gcs)
    add_configs(firestore_db, gcs)
    metastore.StudyArea.get_ref(firestore_db, AREA).update(
        {"registration_id": firestore.DELETE_FIELD}
    )

    assert enqueue.maybe_enqueue(firestore_db, gcs, AREA, created_by="t") is None


def test_manual_legacy_build(firestore_db, gcs):
    area = "Chicago_Predictions"
    register(firestore_db, gcs, area=area)
    add_configs(firestore_db, gcs, area=area, updated=REGISTERED)
    now = datetime.datetime(2026, 12, 3, 9, 0, tzinfo=datetime.timezone.utc)

    m = enqueue.build_manifest(
        firestore_db,
        gcs,
        metastore.StudyArea.get(firestore_db, area),
        request_id=manifest.manual_request_id(now),
        created_by="cli:test",
        queue_bucket=QUEUE,
        replace=True,
        now=now,
    )

    assert m.request_id == "20261203T090000Z-manual"
    assert m.replace
    assert m.scenarios[0].config_name == "Chicago/Rainfall_Data_1.txt"
    assert enqueue.write_manifest(gcs, QUEUE, m)
    assert not enqueue.write_manifest(gcs, QUEUE, m)


def test_partial_grid_only_on_request(firestore_db, gcs):
    register(firestore_db, gcs)
    add_configs(firestore_db, gcs)
    metastore.StudyAreaSpatialChunk.get_ref(firestore_db, AREA, "chunk_1_0").delete()
    study_area = metastore.StudyArea.get(firestore_db, AREA)

    def build(**kwargs):
        return enqueue.build_manifest(
            firestore_db,
            gcs,
            study_area,
            request_id="20261203T090000Z-manual",
            created_by="cli:test",
            queue_bucket=QUEUE,
            **kwargs,
        )

    with pytest.raises(enqueue.NotReady, match="1 chunk records, expected 2"):
        build()
    assert [c.name for c in build(partial_grid=True).chunks] == ["chunk_0_0"]
