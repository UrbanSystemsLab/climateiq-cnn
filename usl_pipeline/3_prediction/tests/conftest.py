import dataclasses
import io
import pathlib

import numpy as np
import pytest

from usl_lib.prediction import manifest as manifest_lib
from usl_models.flood_ml import geo_features
from prediction.orchestrator import queue
from prediction.orchestrator import store as store_lib

REPO = pathlib.Path(__file__).resolve().parents[3]
QUEUE = "test-climateiq-prediction-jobs"
FEATURES = "test-climateiq-study-area-feature-chunks"
OUTPUT = "test-climateiq-predictions"
MODELS = "test-climateiq-flood-models"
MODEL_ID = "20261119-physics-convlstm-p256-1"
AREA = "USA_CA_Watsonville"
DURATIONS = (13, 13, 13, 25, 25, 37, 37, 37, 37)
CHUNK_SIZE = 32
PATCH = 16
CELL = 2.0
X0, Y0 = 600000.0, 4080000.0
CRS = "EPSG:32610"


class FakeModel:
    """Numpy stand-in for the SavedModel; output depends on the patch position."""

    def __init__(self, patch_size: int = PATCH, fixed_batch: int | None = None):
        """Counts rollout calls."""
        self.patch_size = patch_size
        self.fixed_batch = fixed_batch
        self.calls = 0

    def rollout(self, geospatial, temporal_windows, spatiotemporal):
        """[B, T, P, P, 1] depths."""
        self.calls += 1
        b, h, w, _ = geospatial.shape
        t = temporal_windows.shape[1]
        rain = temporal_windows[:, :, -1, 0].reshape(b, t, 1, 1, 1)
        steps = np.arange(1, t + 1, dtype=np.float32).reshape(1, t, 1, 1, 1)
        local = (np.arange(w, dtype=np.float32) / 1000).reshape(1, 1, 1, w, 1)
        geo = geospatial[:, np.newaxis, :, :, :1]
        depth = (geo * 0.01 + rain) * np.sin(steps) + local
        return {"depth": depth.astype(np.float32) + spatiotemporal[:, :1] * 0}

    def patch_final_depth(self, geospatial, temporal_windows, spatiotemporal):
        """Last step."""
        return self.rollout(geospatial, temporal_windows, spatiotemporal)["depth"][
            :, -1
        ]


def npy_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def put(store: store_lib.LocalStore, bucket: str, name: str, data: bytes):
    store.write(bucket, name, data)
    info = store.stat(bucket, name)
    assert info is not None
    return info


def raw_chunk(seed: int, inside: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.random((CHUNK_SIZE, CHUNK_SIZE, 9), dtype=np.float32)
    raw[..., 1] = 0
    if inside:
        raw[4:, 2:, 1] = 1
    raw[..., 2] = (rng.random((CHUNK_SIZE, CHUNK_SIZE)) > 0.8).astype(np.float32)
    return raw


@dataclasses.dataclass
class City:
    store: store_lib.LocalStore
    manifest: manifest_lib.Manifest
    raws: dict[str, np.ndarray]

    def enqueue(self, m: manifest_lib.Manifest | None = None) -> queue.RequestRef:
        """Writes the manifest to the queue."""
        m = m or self.manifest
        ref = queue.RequestRef(m.area, m.request_id)
        assert self.store.create(
            QUEUE, ref.object(manifest_lib.MANIFEST), m.to_json().encode()
        )
        return ref


def make_city(
    store: store_lib.LocalStore,
    area: str = AREA,
    request_id: str = "20261201T120000Z-g1",
    empty: tuple[str, ...] = ("chunk_1_1",),
) -> City:
    chunks, raws = [], {}
    for x in range(2):
        for y in range(2):
            name = f"chunk_{x}_{y}"
            raw = raw_chunk(10 * x + y, inside=name not in empty)
            raws[name] = raw
            obj = f"{area}/scaled_{name}.npy"
            info = put(store, FEATURES, obj, npy_bytes(raw))
            chunks.append(
                manifest_lib.Chunk(
                    name=name,
                    uri=f"gs://{FEATURES}/{obj}",
                    crc32c=info.crc32c,
                    x_ll_corner=X0 + x * CHUNK_SIZE * CELL,
                    y_ll_corner=Y0 + y * CHUNK_SIZE * CELL,
                )
            )
    scenarios = []
    group = manifest_lib.config_group(area)
    for i, duration in enumerate(DURATIONS, start=1):
        vec = np.zeros(manifest_lib.MAX_RAINFALL_STEPS, dtype=np.float32)
        vec[:duration] = np.linspace(0.1, 1.0, duration) * i
        obj = f"rainfall/{group}/Rainfall_Data_{i}.npy"
        info = put(store, FEATURES, obj, npy_bytes(vec))
        scenarios.append(
            manifest_lib.Scenario(
                index=i,
                config_name=manifest_lib.config_name(group, i),
                uri=f"gs://{FEATURES}/{obj}",
                crc32c=info.crc32c,
                rainfall_duration=duration,
            )
        )
    m = manifest_lib.Manifest(
        area=area,
        request_id=request_id,
        created_at="2026-12-01T12:00:00+00:00",
        created_by="test",
        replace=False,
        crs=CRS,
        cell_size=CELL,
        chunk_size=CHUNK_SIZE,
        elevation_min=-5.0,
        elevation_max=95.0,
        output_bucket=OUTPUT,
        chunks=tuple(chunks),
        scenarios=tuple(scenarios),
    )
    m.validate(QUEUE)
    return City(store, m, raws)


def publish_fake_model(store: store_lib.Store, tmp_path: pathlib.Path) -> None:
    src = tmp_path / "savedmodel"
    (src / "variables").mkdir(parents=True)
    (src / "saved_model.pb").write_bytes(b"\x08\x01 fake v2.15.0-rc1-8-g6887368d6d4")
    (src / "variables" / "variables.index").write_bytes(b"index")
    queue.publish_model(store, MODELS, MODEL_ID, src, source="test", created_by="t")


@pytest.fixture
def store(tmp_path) -> store_lib.LocalStore:
    return store_lib.LocalStore(tmp_path / "gcs")


@pytest.fixture
def city(store, tmp_path) -> City:
    publish_fake_model(store, tmp_path)
    return make_city(store)


@pytest.fixture
def no_whitebox(monkeypatch):
    def flow(geo_np, cell_size=2.0):
        return np.zeros((*geo_np.shape[:2], 2), dtype=np.float32)

    monkeypatch.setattr(geo_features, "compute_flow_features", flow)
