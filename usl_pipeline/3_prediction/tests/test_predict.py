import json
import math
import types

import numpy as np
import pytest
import rasterio

from usl_models.flood_ml import geo_features
from prediction.jobs import predict
from prediction.jobs import prep
from prediction.orchestrator import rundir

import conftest


def reference_predict_patch(data, model, batch_size, n_step, chunk_size, patch_size):
    """Reference tiling: one rollout per patch over the whole batch."""
    CHUNK_SIZE, PATCH_SIZE = chunk_size, patch_size
    result = np.zeros((batch_size, n_step, CHUNK_SIZE, CHUNK_SIZE, 1), dtype=np.float32)
    for i in range(int(math.ceil(CHUNK_SIZE / PATCH_SIZE))):
        for j in range(int(math.ceil(CHUNK_SIZE / PATCH_SIZE))):

            if i == int(math.ceil(CHUNK_SIZE / PATCH_SIZE)) - 1:
                x_start = CHUNK_SIZE - PATCH_SIZE
                x_end = CHUNK_SIZE
            else:
                x_start = i * PATCH_SIZE
                x_end = (i + 1) * PATCH_SIZE

            if j == int(math.ceil(CHUNK_SIZE / PATCH_SIZE)) - 1:
                y_start = CHUNK_SIZE - PATCH_SIZE
                y_end = CHUNK_SIZE

            else:
                y_start = j * PATCH_SIZE
                y_end = (j + 1) * PATCH_SIZE

            geospatial_data = data["geospatial"][:, y_start:y_end, x_start:x_end, :]
            spatiotemporal_data = data["spatiotemporal"][
                :, :, y_start:y_end, x_start:x_end, :
            ]

            y_all = model.rollout(
                geospatial=geospatial_data,
                temporal_windows=data["temporal"],
                spatiotemporal=spatiotemporal_data,
            )["depth"]
            result[:, :, y_start:y_end, x_start:x_end, :] = y_all
    return result


def reference_chunk_depth(model, geo, windows, size, patch):
    """Reference depth: last step, buildings zeroed, outside the area NaN."""
    b = geo.shape[0]
    data = {
        "geospatial": geo,
        "temporal": np.asarray([windows] * b, dtype=np.float32),
        "spatiotemporal": np.zeros((b, 5, size, size, 1), dtype=np.float32),
    }
    prediction_max = reference_predict_patch(
        data, model, b, windows.shape[0], size, patch
    )[:, -1]
    prediction_max = prediction_max * (1 - geo[..., 2:3])
    out = []
    for k in range(b):
        depth = prediction_max[k, ..., 0].copy()
        depth[~(geo[k, ..., 1] == 1)] = np.float32("nan")
        out.append(depth)
    return np.stack(out)


def test_patch_starts():
    assert predict.patch_starts(1000, 256) == [0, 256, 512, 744]
    assert predict.patch_starts(256, 256) == [0]
    assert predict.patch_starts(100, 32) == [0, 32, 64, 68]


@pytest.mark.parametrize("size,patch", [(100, 32), (64, 16), (48, 48)])
def test_matches_reference_bit_for_bit(size, patch):
    rng = np.random.default_rng(0)
    geo = rng.random((3, size, size, 12), dtype=np.float32)
    geo[..., 1] = rng.random((3, size, size)) > 0.3
    geo[..., 2] = rng.random((3, size, size)) > 0.7
    rain = np.zeros(864, dtype=np.float32)
    rain[:9] = rng.random(9)
    windows = geo_features.temporal_windows(rain, 9)
    model = conftest.FakeModel(patch_size=patch)

    expected = reference_chunk_depth(model, geo, windows, size, patch)
    final = predict.predict_final_depth(model, geo, windows, patch)
    got = np.stack([predict.finalize_depth(final[k], geo[k]) for k in range(3)])

    np.testing.assert_array_equal(got, expected)
    assert np.isnan(got).any()


def test_finalize_depth():
    geo = np.zeros((2, 2, 12), dtype=np.float32)
    geo[..., 1] = [[1, 1], [1, 0]]
    geo[..., 2] = [[0, 1], [0, 0]]
    raw = np.full((2, 2, 1), 0.5, dtype=np.float32)
    depth = predict.finalize_depth(raw, geo)
    np.testing.assert_array_equal(depth[0], [0.5, 0.0])
    assert depth[1, 0] == 0.5 and np.isnan(depth[1, 1])


def test_signature_dims():
    def fn(*shapes, positional=False):
        def sig(s):
            spec = types.SimpleNamespace(shape=s, name="geospatial")
            return ((spec,), {}) if positional else ((), {"geospatial": spec})

        concretes = [
            types.SimpleNamespace(structured_input_signature=sig(s)) for s in shapes
        ]
        return types.SimpleNamespace(concrete_functions=concretes)

    assert predict.signature_dims(fn((None, 256, 256, 12), positional=True)) == (
        None,
        256,
    )

    assert predict.signature_dims(fn((None, 256, 256, 12))) == (None, 256)
    assert predict.signature_dims(fn((8, 256, 256, 12))) == (8, 256)
    assert predict.signature_dims(fn((8, 256, 256, 12), (4, 256, 256, 12))) == (
        None,
        256,
    )
    assert predict.signature_dims(types.SimpleNamespace()) == (None, None)


def _prepared_run(city, tmp_path, no_whitebox) -> rundir.RunDir:
    run_dir = rundir.RunDir(tmp_path / "run")
    run_dir.ensure(
        city.manifest.to_json(),
        {
            "queue_bucket": conftest.QUEUE,
            "models_bucket": conftest.MODELS,
            "model_id": conftest.MODEL_ID,
        },
    )
    assert prep.run(run_dir, city.store) == 0
    return run_dir


def test_prep_builds_inputs_once(city, tmp_path, no_whitebox):
    run_dir = _prepared_run(city, tmp_path, no_whitebox)
    doc = json.loads(run_dir.prep_path.read_text())
    assert doc["empty"] == ["chunk_1_1"]
    assert sorted(doc["chunks"]) == ["chunk_0_0", "chunk_0_1", "chunk_1_0"]
    geo = np.load(run_dir.inputs_dir / "chunk_0_0.npy")
    assert geo.shape == (conftest.CHUNK_SIZE, conftest.CHUNK_SIZE, 12)
    raw = city.raws["chunk_0_0"]
    np.testing.assert_allclose(geo[..., 0], raw[..., 0] * 100.0 - 5.0, rtol=1e-6)
    assert (run_dir.model_dir / "saved_model.pb").is_file()
    assert (run_dir.rain_dir / "9.npy").is_file()


def test_prep_fatal_on_changed_input(city, tmp_path, no_whitebox):
    conftest.put(
        city.store,
        conftest.FEATURES,
        f"{conftest.AREA}/scaled_chunk_0_1.npy",
        conftest.npy_bytes(conftest.raw_chunk(99)),
    )
    run_dir = rundir.RunDir(tmp_path / "run")
    run_dir.ensure(
        city.manifest.to_json(),
        {"models_bucket": conftest.MODELS, "model_id": conftest.MODEL_ID},
    )
    assert prep.run(run_dir, city.store) == 1
    assert "changed" in run_dir.fatal_reason()
    assert not run_dir.prep_path.exists()


def test_prep_in_worker_processes(city, tmp_path, monkeypatch):
    monkeypatch.setenv("WBT_PATH", "")
    run_dir = rundir.RunDir(tmp_path / "run")
    run_dir.ensure(
        city.manifest.to_json(),
        {"models_bucket": conftest.MODELS, "model_id": conftest.MODEL_ID},
    )
    monkeypatch.setattr(
        prep,
        "_prepare_in_worker",
        lambda path, index: prep.prepare_chunk(
            city.store, rundir.RunDir(path), city.manifest, index
        ),
    )
    monkeypatch.setattr(
        geo_features,
        "compute_flow_features",
        lambda g, cell_size: np.zeros((*g.shape[:2], 2), np.float32),
    )

    class _Pool:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, *iterables):
            return map(fn, *iterables)

    monkeypatch.setattr(prep.concurrent.futures, "ProcessPoolExecutor", _Pool)
    assert prep.run(run_dir, city.store, workers=4) == 0
    assert len(json.loads(run_dir.prep_path.read_text())["chunks"]) == 3


def test_predict_writes_tifs_and_resumes(city, tmp_path, no_whitebox):
    run_dir = _prepared_run(city, tmp_path, no_whitebox)
    model = conftest.FakeModel()
    assert predict.run(run_dir, 4, model=model, batch_size=2) == 0
    tifs = sorted(p.name for p in run_dir.out_dir(4).glob("*.tif"))
    assert tifs == ["chunk_0_0.tif", "chunk_0_1.tif", "chunk_1_0.tif"]
    done = json.loads(run_dir.done_path(4).read_text())
    assert done["predicted"] == 3 and done["timesteps"] == 25

    with rasterio.open(run_dir.out_dir(4) / "chunk_1_0.tif") as src:
        assert src.crs.to_string() == conftest.CRS
        assert src.transform.c == conftest.X0 + conftest.CHUNK_SIZE * conftest.CELL
        assert src.transform.f == conftest.Y0 + conftest.CHUNK_SIZE * conftest.CELL
        data = src.read(1)
    geo = np.load(run_dir.inputs_dir / "chunk_1_0.npy")
    np.testing.assert_array_equal(np.isnan(data), geo[..., 1] != 1)

    (run_dir.out_dir(5) / "chunk_0_0.tif").parent.mkdir(parents=True)
    (run_dir.out_dir(4) / "chunk_0_0.tif").rename(run_dir.out_dir(5) / "chunk_0_0.tif")
    model = conftest.FakeModel()
    assert predict.run(run_dir, 5, model=model, batch_size=8) == 0
    assert json.loads(run_dir.done_path(5).read_text())["predicted"] == 2
    patches = len(predict.patch_starts(conftest.CHUNK_SIZE, conftest.PATCH)) ** 2
    assert model.calls == patches


def test_predict_respects_fixed_batch(city, tmp_path, no_whitebox):
    run_dir = _prepared_run(city, tmp_path, no_whitebox)
    model = conftest.FakeModel(fixed_batch=1)
    assert predict.run(run_dir, 1, model=model, batch_size=50) == 0
    assert json.loads(run_dir.done_path(1).read_text())["batch_size"] == 1
