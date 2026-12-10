"""The prep job: fetch the model and inputs, build every chunk's 12-channel input."""

import concurrent.futures
import logging
import multiprocessing
import os
import pathlib
import tempfile

import numpy as np

from usl_lib.prediction import manifest
from usl_models.flood_ml import geo_features
from prediction.orchestrator import queue
from prediction.orchestrator import rundir
from prediction.orchestrator import store as store_lib

log = logging.getLogger(__name__)


def build_geospatial(
    raw: np.ndarray, elevation_min: float, elevation_max: float, cell_size: float
) -> np.ndarray | None:
    """Turns a scaled (H, W, 9) chunk into the (H, W, 12) model input.

    Unscales channel 0 to metres for every pixel, inside the study area or not.

    Returns:
        None if no pixel is inside the study area.
    """
    if not (raw[..., 1] == 1).any():
        return None
    geo = raw.astype(np.float32)
    geo[..., 0] = geo[..., 0] * (elevation_max - elevation_min) + elevation_min
    return geo_features.compute_geospatial(geo, cell_size=cell_size)


def _split_gs(uri: str) -> tuple[str, str]:
    bucket, name = uri[len("gs://") :].split("/", 1)
    return bucket, name


_worker_store: store_lib.Store | None = None


def _init_worker(spec: list[str]) -> None:
    global _worker_store
    _worker_store = store_lib.from_spec(spec)


def prepare_chunk(
    store: store_lib.Store, run: rundir.RunDir, m: manifest.Manifest, index: int
) -> bool:
    """Builds one chunk's input. Returns False if the chunk is outside the area."""
    chunk = m.chunks[index]
    out = run.inputs_dir / f"{chunk.name}.npy"
    empty = run.inputs_dir / f"{chunk.name}.empty"
    if out.exists():
        return True
    if empty.exists():
        return False

    bucket, name = _split_gs(chunk.uri)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        local = pathlib.Path(tmp) / "raw.npy"
        store.download(bucket, name, local, crc32c=chunk.crc32c)
        raw = np.load(local)
    expected = (m.chunk_size, m.chunk_size, 9)
    if raw.shape != expected:
        raise ValueError(f"{chunk.uri} has shape {raw.shape}, expected {expected}")

    geo = build_geospatial(raw, m.elevation_min, m.elevation_max, m.cell_size)
    if geo is None:
        rundir.atomic_write_bytes(empty, b"")
        return False
    part = out.with_name(out.name + ".part")
    with open(part, "wb") as f:
        np.save(f, geo)
    os.replace(part, out)
    return True


def _prepare_in_worker(run_path: str, index: int) -> bool:
    assert _worker_store is not None
    run = rundir.RunDir(pathlib.Path(run_path))
    return prepare_chunk(_worker_store, run, run.manifest(), index)


def run(run_dir: rundir.RunDir, store: store_lib.Store, workers: int = 1) -> int:
    """Runs the prep job. Returns the process exit code."""
    m = run_dir.manifest()
    state = run_dir.load_state()
    try:
        if state.get("model_id"):
            queue.fetch_model(
                store, state["models_bucket"], state["model_id"], run_dir.model_dir
            )
        elif not (run_dir.model_dir / "saved_model.pb").is_file():
            raise FileNotFoundError(f"No model in {run_dir.model_dir}")
        for s in m.scenarios:
            path = run_dir.rain_dir / f"{s.index}.npy"
            if not path.exists():
                store.download(*_split_gs(s.uri), path, crc32c=s.crc32c)

        run_dir.inputs_dir.mkdir(parents=True, exist_ok=True)
        indices = range(len(m.chunks))
        if workers <= 1:
            results = [prepare_chunk(store, run_dir, m, i) for i in indices]
        else:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(store.spec(),),
            ) as pool:
                paths = [str(run_dir.path)] * len(m.chunks)
                results = list(pool.map(_prepare_in_worker, paths, indices))
    except store_lib.InputChanged as e:
        run_dir.write_fatal(f"Input changed after the request was queued: {e}")
        log.error("%s", e)
        return 1

    with_data = [c.name for c, ok in zip(m.chunks, results) if ok]
    rundir.atomic_write_json(
        run_dir.prep_path,
        {
            "chunks": with_data,
            "empty": [c.name for c, ok in zip(m.chunks, results) if not ok],
            "model_id": state.get("model_id"),
            "wbt_path": os.environ.get("WBT_PATH"),
        },
    )
    empty = len(results) - len(with_data)
    log.info("%d chunks prepared, %d empty", len(with_data), empty)
    return 0
