"""Model inputs derived from stage 2 features: DEM sink, D8 flow, rainfall windows.

Shared by training and prediction. No TensorFlow import.
"""

import os
import pathlib
import tempfile

import numpy as np
from scipy.ndimage import uniform_filter

N_FLOOD_MAPS = 5
M_RAINFALL = 6


def compute_dem_sink_channel(geo_np: np.ndarray) -> np.ndarray:
    """Compute DEM sink depth as a 10th geospatial channel.

    Identifies pixels locally lower than their neighbourhood (DEM depressions)
    weighted by surrounding imperviousness.

    Channel layout (feature_raster_transformers.py):
        ch0 = elevation   ch1 = valid mask   ch4 = K_s (0=impervious)

    Args:
        geo_np: (H, W, C) geospatial features, C >= 5.

    Returns:
        (H, W, 1) float32, normalised [0, 1].
    """
    elev = geo_np[:, :, 0].astype(np.float64)
    valid = geo_np[:, :, 1].astype(np.float64)
    imperv = ((geo_np[:, :, 4] == 0) & (valid > 0)).astype(np.float64)

    neigh = 80  # ~160 m neighbourhood at 2 m/px resolution
    local_mean = uniform_filter(elev * valid, size=neigh) / np.maximum(
        uniform_filter(valid, size=neigh), 1e-9
    )
    sink = np.maximum(0.0, local_mean - elev) * valid
    local_imperv = uniform_filter(imperv, size=neigh) / np.maximum(
        uniform_filter(valid, size=neigh), 1e-9
    )
    potential = sink * (0.2 + 0.8 * local_imperv)

    max_pot = float(potential.max())
    ch = (
        (potential / max_pot).astype(np.float32)
        if max_pot > 1e-9
        else np.zeros(geo_np.shape[:2], dtype=np.float32)
    )
    return ch[:, :, np.newaxis]


def compute_flow_features(geo_np: np.ndarray, cell_size: float = 2.0) -> np.ndarray:
    """D8 flow direction and flow accumulation via WhiteboxTools on the chunk DEM.

    Per-chunk D8 hydrology; water is routed within the chunk only.

    Channels:
        ch10: D8 pointer codes (1, 2, 4, ..., 128) divided by 255.
        ch11: log1p of upstream cell count, divided by its chunk max.

    Uses the WhiteboxTools binary in `$WBT_PATH` when set.

    Args:
        geo_np: (H, W, C) geospatial features; ch0 elevation, ch1 valid mask.
        cell_size: Metres per pixel.

    Returns:
        (H, W, 2) float32.

    Raises:
        RuntimeError: A WhiteboxTools call failed.
    """
    import rasterio
    from rasterio.transform import Affine
    import whitebox

    H, W = geo_np.shape[:2]
    valid = geo_np[:, :, 1].astype(np.float32)
    elev = geo_np[:, :, 0].astype(np.float32) * valid

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        dem_tif = tmp_path / "dem.tif"
        tr = Affine(cell_size, 0, 0, 0, -cell_size, H * cell_size)
        with rasterio.open(
            dem_tif,
            "w",
            driver="GTiff",
            height=H,
            width=W,
            count=1,
            dtype="float32",
            transform=tr,
            crs="EPSG:3857",
        ) as f:
            f.write(elev[np.newaxis])

        wbt = whitebox.WhiteboxTools()
        if os.environ.get("WBT_PATH"):
            wbt.set_whitebox_dir(os.environ["WBT_PATH"])
        wbt.set_working_dir(str(tmp_path))
        wbt.set_verbose_mode(False)

        fdir_tif = tmp_path / "fdir.tif"
        facc_tif = tmp_path / "facc.tif"
        code = wbt.d8_pointer(dem=str(dem_tif), output=str(fdir_tif), esri_pntr=False)
        if code or not fdir_tif.exists():
            raise RuntimeError("WhiteboxTools d8_pointer failed")
        code = wbt.d8_flow_accumulation(
            i=str(fdir_tif),
            output=str(facc_tif),
            out_type="cells",
            log=False,
            clip=False,
            pntr=True,
            esri_pntr=False,
        )
        if code or not facc_tif.exists():
            raise RuntimeError("WhiteboxTools d8_flow_accumulation failed")

        with rasterio.open(fdir_tif) as f:
            fdir = f.read(1).astype(np.float32) / 255.0
        with rasterio.open(facc_tif) as f:
            facc_raw = f.read(1).astype(np.float32)
            facc_log = np.log1p(np.maximum(facc_raw, 0.0))
            facc = facc_log / max(float(facc_log.max()), 1e-9)

    return np.stack([fdir * valid, facc * valid], axis=-1).astype(np.float32)


def compute_geospatial(geo_np: np.ndarray, cell_size: float = 2.0) -> np.ndarray:
    """Appends DEM sink (ch9) and flow features (ch10-11) to raw (H, W, 9) features.

    Returns:
        (H, W, 12) float32.
    """
    sink = compute_dem_sink_channel(geo_np)
    flow = compute_flow_features(geo_np, cell_size=cell_size)
    return np.concatenate([geo_np, sink, flow], axis=-1)


def build_temporal_v2(temporal_vec: np.ndarray) -> np.ndarray:
    """Builds the (T, 6) temporal feature matrix matching training v2."""
    v = temporal_vec.astype(np.float32)
    T = len(v)
    cumsum = np.cumsum(v)
    total = cumsum[-1] if cumsum[-1] > 0 else 1.0
    running_max = np.maximum.accumulate(v)
    delta_rate = np.concatenate([[0.0], np.diff(v)])
    return np.stack(
        [
            v,
            cumsum / total,
            delta_rate,
            np.log1p(cumsum),
            running_max,
            np.arange(T, dtype=np.float32) / max(T - 1, 1),
        ],
        axis=1,
    ).astype(np.float32)


def extract_temporal(t: int, n: int, temporal: np.ndarray) -> np.ndarray:
    """Returns the n steps before t, zero-padded at the front: (n, D) float32."""
    (_, D) = temporal.shape
    zeros = np.zeros((max(n - t, 0), D), dtype=np.float32)
    data = temporal[max(t - n, 0) : t].astype(np.float32)
    return np.concatenate([zeros, data], axis=0)


def temporal_windows(
    rainfall_vec: np.ndarray, duration: int, n: int = N_FLOOD_MAPS
) -> np.ndarray:
    """Model rainfall input for one scenario.

    Args:
        rainfall_vec: The full padded rainfall vector (864 steps).
        duration: Number of rainfall timesteps to predict.
        n: Window length.

    Returns:
        (duration, n, 6) float32 windows for t = 0 .. duration - 1.
    """
    temporal_2d = build_temporal_v2(rainfall_vec)
    return np.stack([extract_temporal(k, n, temporal_2d) for k in range(duration)])
