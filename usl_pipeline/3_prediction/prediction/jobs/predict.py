"""The prediction task of one rainfall scenario: final flood depth for every chunk.

Reads only the run directory written by prep; never touches GCS.
"""

import concurrent.futures
import json
import logging
import math
import os
import pathlib
import time
from typing import Iterator, Protocol, Sequence

import numpy as np

from usl_models.flood_ml import geo_features
from prediction.jobs import rasters
from prediction.orchestrator import rundir

log = logging.getLogger(__name__)

PATCH_SIZE = 256
DEFAULT_BATCH_SIZE = 50


class Model(Protocol):
    patch_size: int
    fixed_batch: int | None

    def patch_final_depth(
        self,
        geospatial: np.ndarray,
        temporal_windows: np.ndarray,
        spatiotemporal: np.ndarray,
    ) -> np.ndarray:
        """Last step of `rollout(...)["depth"]`: [B, P, P, 1]."""
        ...


def signature_dims(fn) -> tuple[int | None, int | None]:
    """(batch, patch) sizes fixed by a restored `rollout`, or None where dynamic."""
    batches, patches = set(), set()
    for concrete in getattr(fn, "concrete_functions", None) or []:
        args, kwargs = concrete.structured_input_signature
        specs = {getattr(s, "name", None): s for s in args} | dict(kwargs)
        spec = specs.get("geospatial")
        if spec is None:
            return None, None
        batches.add(spec.shape[0])
        patches.add(spec.shape[1])
    batch = batches.pop() if len(batches) == 1 else None
    patch = patches.pop() if len(patches) == 1 else None
    return batch, patch


class TfModel:
    """The SavedModel's `rollout`, with TF imported only when used."""

    def __init__(self, path: pathlib.Path) -> None:
        """Loads the SavedModel at `path`."""
        import tensorflow as tf

        self._tf = tf
        self._model = tf.saved_model.load(str(path))
        self.fixed_batch, patch = signature_dims(self._model.rollout)
        self.patch_size = patch or PATCH_SIZE
        log.info(
            "Loaded %s on %s; batch %s, patch %d",
            path,
            [d.name for d in tf.config.list_logical_devices("GPU")] or "CPU",
            self.fixed_batch or "dynamic",
            self.patch_size,
        )

    def patch_final_depth(
        self,
        geospatial: np.ndarray,
        temporal_windows: np.ndarray,
        spatiotemporal: np.ndarray,
    ) -> np.ndarray:
        """See Model."""
        tf = self._tf
        b = geospatial.shape[0]
        inputs = [geospatial, temporal_windows, spatiotemporal]
        if self.fixed_batch is not None and b != self.fixed_batch:
            if b > self.fixed_batch:
                raise ValueError(
                    f"Batch {b} exceeds the model's fixed batch {self.fixed_batch}"
                )
            inputs = [
                np.concatenate(
                    [x, np.zeros((self.fixed_batch - b, *x.shape[1:]), x.dtype)]
                )
                for x in inputs
            ]
        depth = self._model.rollout(
            geospatial=tf.constant(inputs[0]),
            temporal_windows=tf.constant(inputs[1]),
            spatiotemporal=tf.constant(inputs[2]),
        )["depth"]
        return depth[:, -1].numpy()[:b]


def patch_starts(size: int, patch: int = PATCH_SIZE) -> list[int]:
    """Patch offsets along one axis; the last patch is shifted to end at `size`."""
    n = int(math.ceil(size / patch))
    return [size - patch if i == n - 1 else i * patch for i in range(n)]


def predict_final_depth(
    model: Model,
    geospatial: np.ndarray,
    windows: np.ndarray,
    patch: int = PATCH_SIZE,
) -> np.ndarray:
    """Depth at the rollout's last step for a batch of chunks.

    Patches are predicted in x-major order; the last patch along each axis ends at
    the chunk edge and overwrites the overlap. The last step is taken per patch.

    Args:
        model: The model.
        geospatial: [B, S, S, 12] chunk inputs.
        windows: [T, 5, 6] rainfall windows of the scenario.
        patch: Patch size the model was exported for.

    Returns:
        [B, S, S, 1] float32.
    """
    b, size = geospatial.shape[0], geospatial.shape[1]
    temporal = np.ascontiguousarray(
        np.broadcast_to(windows.astype(np.float32), (b, *windows.shape))
    )
    spatiotemporal = np.zeros(
        (b, geo_features.N_FLOOD_MAPS, patch, patch, 1), dtype=np.float32
    )
    result = np.zeros((b, size, size, 1), dtype=np.float32)
    starts = patch_starts(size, patch)
    for x0 in starts:
        for y0 in starts:
            area = geospatial[:, y0 : y0 + patch, x0 : x0 + patch, 1] == 1
            used = area.any(axis=(1, 2))
            if not used.any():
                continue
            result[used, y0 : y0 + patch, x0 : x0 + patch, :] = model.patch_final_depth(
                np.ascontiguousarray(
                    geospatial[used, y0 : y0 + patch, x0 : x0 + patch, :]
                ),
                temporal[used],
                spatiotemporal[used],
            )
    return result


def finalize_depth(raw: np.ndarray, geospatial: np.ndarray) -> np.ndarray:
    """Zeroes buildings and blanks pixels outside the study area: [S, S]."""
    depth = (raw * (np.float32(1) - geospatial[..., 2:3]))[..., 0]
    depth[geospatial[..., 1] != 1] = rasters.NODATA
    return depth


def _batches(names: Sequence[str], size: int) -> Iterator[list[str]]:
    for i in range(0, len(names), size):
        yield list(names[i : i + size])


def _load(inputs_dir: pathlib.Path, names: list[str]) -> np.ndarray:
    return np.stack([np.load(inputs_dir / f"{n}.npy") for n in names])


def run(
    run_dir: rundir.RunDir,
    scenario: int,
    *,
    model: Model | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Runs one scenario. Returns the process exit code."""
    m = run_dir.manifest()
    prep = json.loads(run_dir.prep_path.read_text())
    s = next(x for x in m.scenarios if x.index == scenario)
    windows = geo_features.temporal_windows(
        np.load(run_dir.rain_dir / f"{scenario}.npy"), s.rainfall_duration
    )
    chunks = {c.name: c for c in m.chunks}
    out = run_dir.out_dir(scenario)
    out.mkdir(parents=True, exist_ok=True)
    todo = [n for n in prep["chunks"] if not (out / f"{n}.tif").exists()]
    log.info(
        "Scenario %d: %d of %d chunks to predict, T=%d",
        scenario,
        len(todo),
        len(prep["chunks"]),
        len(windows),
    )

    started = time.monotonic()
    if todo:
        if model is None:
            model = TfModel(run_dir.model_dir)
        if model.fixed_batch:
            batch_size = min(batch_size, model.fixed_batch)
        batches = list(_batches(todo, batch_size))
        with concurrent.futures.ThreadPoolExecutor(
            1
        ) as reader, concurrent.futures.ThreadPoolExecutor(2) as writer:
            pending_write: list[concurrent.futures.Future] = []
            next_geo = reader.submit(_load, run_dir.inputs_dir, batches[0])
            for i, names in enumerate(batches):
                geo = next_geo.result()
                if i + 1 < len(batches):
                    next_geo = reader.submit(_load, run_dir.inputs_dir, batches[i + 1])
                final = predict_final_depth(model, geo, windows, model.patch_size)
                for f in pending_write:
                    f.result()
                pending_write = []
                for k, name in enumerate(names):
                    c = chunks[name]
                    profile = rasters.chunk_profile(
                        m.crs, c.x_ll_corner, c.y_ll_corner, m.cell_size, m.chunk_size
                    )
                    pending_write.append(
                        writer.submit(
                            rasters.write_tif_atomic,
                            out / f"{name}.tif",
                            finalize_depth(final[k], geo[k]),
                            profile,
                        )
                    )
                log.info("Scenario %d: batch %d/%d", scenario, i + 1, len(batches))
            for f in pending_write:
                f.result()

    rundir.atomic_write_json(
        run_dir.done_path(scenario),
        {
            "chunks": len(prep["chunks"]),
            "predicted": len(todo),
            "seconds": round(time.monotonic() - started, 1),
            "batch_size": batch_size,
            "timesteps": len(windows),
            "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "node": os.environ.get("SLURMD_NODENAME"),
        },
    )
    return 0
