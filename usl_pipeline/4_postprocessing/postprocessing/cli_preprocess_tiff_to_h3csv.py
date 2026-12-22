"""cli_preprocess_tiff_to_h3csv.py.

Preprocessing pipeline: per-city, per-scenario GeoTIFF -> merged multi-scenario H3 CSV.

Steps:
  1. For each scenario (e.g. Rainfall_Data_1.txt ... Rainfall_Data_9.txt):
       a. Download 2m mosaic GeoTIFF from climateiq-predictions bucket
       b. Resample 2m -> 10m (average)
  2. Convert all scenarios to H3 cells at res 12 (jittered sampling) window-by-window
  3. Aggregate each scenario bottom-up: res 12 -> 11 -> 10 -> ... -> 6
  4. Merge all scenario DataFrames on (cell_code, h3_res) -> single CSV
     Columns: cell_code, h3_res, flood_depth_1y, flood_depth_5y, ... flood_depth_1000y

GCS path expected:
  flood_predictions/{city_folder}/{config_prefix}/{scenario_file}/
  {mosaic_filename}
  e.g. flood_predictions/Atlanta_Prediction/Atlanta_config/
  Rainfall_Data_1.txt/
  Atlanta_Prediction_mosaic_peak_wgs84.tif
"""

import gc
import os
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv
import rasterio
from rasterio.transform import xy
from rasterio.warp import (
    Resampling,
    calculate_default_transform,
    reproject,
)
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

import h3.api.basic_int as h3

# ── Constants ────────────────────────────────────────────────────────────────

WINDOW_SIZE = 1024  # pixels per processing tile
JITTER_SAMPLES = 3  # jitter grid size for res-12 (3×3 = 9 samples)
H3_BASE_RES = 12  # finest resolution — computed directly from pixels
H3_PARENT_RESOLUTIONS = list(range(11, 5, -1))  # 11→6, aggregated bottom-up
RESAMPLE_FACTOR = 5.0  # 2m -> 10m
WET_THRESHOLD = 0.01  # meters; pixels below this are dry
MAX_CONCURRENT_SCENARIOS = 3  # parallel scenario processing (each uses n_workers procs)


# ── Step 1: Resample 2m -> 10m ────────────────────────────────────────────────


def resample_to_10m(src_path: str, dst_path: str) -> None:
    """Downsample a 2m GeoTIFF to ~10m using average resampling."""
    with rasterio.open(src_path, NUM_THREADS=4) as src:
        new_w = max(1, int(src.width / RESAMPLE_FACTOR))
        new_h = max(1, int(src.height / RESAMPLE_FACTOR))

        dst_transform, width, height = calculate_default_transform(
            src.crs,
            src.crs,
            src.width,
            src.height,
            *src.bounds,
            dst_width=new_w,
            dst_height=new_h,
        )

        meta = src.meta.copy()
        meta.update(
            {
                "transform": dst_transform,
                "width": width,
                "height": height,
                "compress": "deflate",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
            }
        )

        with rasterio.open(dst_path, "w", **meta) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=src.crs,
                resampling=Resampling.average,
                num_threads=4,
            )


# ── Step 2: Tiff -> H3 (worker) ───────────────────────────────────────────────


def _read_window(tiff_path: str, window: Window) -> np.ndarray:
    with rasterio.open(tiff_path) as src:
        return src.read(1, window=window, masked=True).filled(np.nan)


def _p90_by_cell(cells: np.ndarray, vals: np.ndarray) -> pd.DataFrame:
    """Compute np.percentile(vals, 90) and the count of each cell's vals."""
    codes, cells = pd.factorize(cells)
    counts = np.bincount(codes)
    vals = vals[np.argsort(codes)]
    starts = np.cumsum(counts) - counts
    p90 = np.empty(len(cells))
    for n in np.unique(counts):
        same = counts == n
        rows = starts[same][:, None] + np.arange(n)
        p90[same] = np.percentile(vals[rows], 90, axis=1)
    return pd.DataFrame({"cell_code": cells, "p90": p90, "count": counts})


def _process_window(args: Tuple) -> Optional[List[pd.DataFrame]]:
    """Worker: compute p90 of wet pixel values per H3 res-12 cell.

    Returns each tiff's cell_code, p90_value and sample_count, or None.
    Only pixels above WET_THRESHOLD are kept (prop_p90wet method).
    Computing p90 per-window keeps memory bounded — the caller
    merges across windows with a weighted average.
    """
    tiff_paths, window = args
    cells = []
    offsets = np.linspace(-0.4, 0.4, JITTER_SAMPLES)

    with rasterio.open(tiff_paths[0]) as src:
        data = np.stack([_read_window(path, window) for path in tiff_paths])
        transform = src.transform
        crs = src.crs

        mask = data > WET_THRESHOLD

        if not mask.any():
            return None

        rows, cols = np.where(mask.any(axis=0))
        vals = data[:, rows, cols].astype(float)
        abs_rows = rows + window.row_off
        abs_cols = cols + window.col_off

        base_xs, base_ys = xy(transform, abs_rows, abs_cols, offset="center")

        for dy in offsets:
            for dx in offsets:
                xs = [x + dx * transform.a for x in base_xs]
                ys = [y + dy * abs(transform.e) for y in base_ys]
                lons, lats = warp_transform(crs, "EPSG:4326", xs, ys)
                for lat, lon in zip(lats, lons):
                    cells.append(h3.latlng_to_cell(lat, lon, H3_BASE_RES))

    all_cells = np.array(cells)
    results = []
    for val in vals:
        samples = np.tile(val, JITTER_SAMPLES**2)
        wet = samples > WET_THRESHOLD
        results.append(_p90_by_cell(all_cells[wet], samples[wet]))
    return results


def _aggregate_bottom_up(res12_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate res-12 H3 cells bottom-up through res 11 down to res 6.

    Each parent cell's value is the mean of its children's values.
    This preserves spatial variance — large cells reflect the distribution
    of their children rather than independently sampling raw pixels.
    """
    all_frames = [res12_df]
    child_df = res12_df

    for parent_res in H3_PARENT_RESOLUTIONS:
        parents = child_df["cell_code"].apply(
            lambda c, r=parent_res: h3.cell_to_parent(c, r)
        )
        agg = (
            child_df.assign(parent=parents)
            .groupby("parent", as_index=False)["value"]
            .mean()
        )
        agg = agg.rename(columns={"parent": "cell_code"})
        agg["h3_res"] = parent_res
        all_frames.append(agg)
        child_df = agg

    result = pd.concat(all_frames, ignore_index=True)
    print(
        "    [aggregate] bottom-up: "
        + ", ".join(
            f"res {r}: {int((result['h3_res'] == r).sum()):,}"
            for r in [H3_BASE_RES] + H3_PARENT_RESOLUTIONS
        )
    )
    return result


def _grid(tiff_path: str) -> Tuple:
    with rasterio.open(tiff_path) as src:
        return src.shape, src.transform


def tiff_to_h3_dataframes(
    tiffs: Dict[str, str], n_workers: int = 4
) -> Dict[str, pd.DataFrame]:
    """Convert 10m GeoTIFFs with the same grid to H3 DataFrames (res 6-12, bottom-up).

    Columns: cell_code, h3_res, and the DataFrame's key in tiffs.
    """
    paths = list(tiffs.values())
    if len({_grid(path) for path in paths}) > 1:
        raise ValueError(f"GeoTIFFs have different grids: {paths}")

    with rasterio.open(paths[0]) as src:
        windows = [
            Window(
                col,
                row,
                min(WINDOW_SIZE, src.width - col),
                min(WINDOW_SIZE, src.height - row),
            )
            for row in range(0, src.height, WINDOW_SIZE)
            for col in range(0, src.width, WINDOW_SIZE)
        ]

    print(f"    [tiff->h3] {len(windows)} windows, {n_workers} workers")

    args = [(paths, w) for w in windows]
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = [r for r in executor.map(_process_window, args) if r is not None]

    dfs = {}
    for name, window_dfs in zip(tiffs, zip(*results)):
        df = pd.concat(window_dfs)
        codes, cells = pd.factorize(df["cell_code"])
        p90_weighted = np.bincount(codes, weights=df["p90"] * df["count"])
        count = np.bincount(codes, weights=df["count"])
        res12_df = pd.DataFrame(
            {"cell_code": cells, "h3_res": H3_BASE_RES, "value": p90_weighted / count}
        )
        print(f"    [tiff->h3] {name} res 12: {len(res12_df):,} cells")
        dfs[name] = _aggregate_bottom_up(res12_df).rename(columns={"value": name})
    return dfs


def _write_csv(df: pd.DataFrame, path: str) -> None:
    """Write what df.to_csv(path, index=False) would, faster, with cell_code as text."""
    df = df.assign(cell_code=df["cell_code"].map(h3.int_to_str))
    options = pa.csv.WriteOptions(include_header=False, quoting_style="none")
    with open(path, "wb") as f:
        f.write((",".join(df.columns) + "\n").encode())
        pa.csv.write_csv(pa.Table.from_pandas(df, preserve_index=False), f, options)


# ── Step 3: Process all scenarios for one city ────────────────────────────────


def get_tiff_bbox_wgs84(tiff_path: str) -> Tuple[float, float, float, float]:
    """Return (minx, miny, maxx, maxy) bounding box in WGS84 for a GeoTIFF."""
    with rasterio.open(tiff_path) as src:
        bounds = src.bounds
        # If already WGS84 return directly, else reproject bounds corners
        if src.crs and src.crs.to_epsg() == 4326:
            return (bounds.left, bounds.bottom, bounds.right, bounds.top)
        # Reproject the four corners to WGS84
        xs = [bounds.left, bounds.right, bounds.left, bounds.right]
        ys = [bounds.bottom, bounds.bottom, bounds.top, bounds.top]
        lons, lats = warp_transform(src.crs, "EPSG:4326", xs, ys)
        return (min(lons), min(lats), max(lons), max(lats))


def preprocess_city(
    city_config: dict,
    scenario_mapping: dict,
    work_dir: str,
    n_workers: int = 4,
    intermediates_bucket: Optional[str] = None,
    intermediates_prefix: str = "intermediates",
) -> Tuple[str, Optional[Tuple[float, float, float, float]]]:
    """Download all scenario tiffs for a city, convert to H3, merge into one CSV.

    Args:
        city_config: City entry from cities_config.yaml
            (must have 'predictions' key).
        scenario_mapping: Ordered dict mapping scenario
            filename -> column name, e.g.
            {"Rainfall_Data_1.txt": "flood_depth_1y", ...}
        work_dir: Local temp directory.
        n_workers: Parallel workers for window processing
            within each scenario.
        intermediates_bucket: If set, upload 10m TIFFs and
            per-scenario CSVs to this GCS bucket.
        intermediates_prefix: GCS prefix for intermediate
            files (default: "intermediates").

    Returns:
        (csv_path, bbox) where bbox is
        (minx, miny, maxx, maxy) in WGS84, captured from
        the first scenario tiff to use for spatial clipping.
    """
    from google.cloud import storage

    pred = city_config["predictions"]
    src_bucket_name = pred["bucket"]
    city_folder = pred["city_folder"]  # e.g. "Atlanta_Prediction"
    config_prefix = pred["config_prefix"]  # e.g. "Atlanta_config"
    mosaic_filename = pred[
        "mosaic_filename"
    ]  # e.g. "Atlanta_Prediction_mosaic_peak_wgs84.tif"
    city_name = city_config["name"]

    gcs_client = storage.Client()
    src_bucket = gcs_client.bucket(src_bucket_name)

    # Set up intermediates bucket if provided
    int_bucket = None
    if intermediates_bucket:
        int_bucket = gcs_client.bucket(intermediates_bucket)

    tiffs: Dict[str, str] = {}
    tiff_bbox: Optional[Tuple[float, float, float, float]] = None

    _bbox_lock = threading.Lock()

    def _process_one_scenario(scenario_file, col_name):
        nonlocal tiff_bbox

        blob_path = (
            f"flood_predictions/{city_folder}/"
            f"{config_prefix}%2F{scenario_file}/{mosaic_filename}"
        )
        print(
            f"  [preprocess] {city_name} | {col_name}"
            f" <- gs://{src_bucket_name}/{blob_path}"
        )

        local_2m = os.path.join(work_dir, f"_raw_{col_name}.tif")
        local_10m = os.path.join(work_dir, f"_10m_{col_name}.tif")

        try:
            src_bucket.blob(blob_path).download_to_filename(local_2m)
        except Exception as e:
            print(f"    WARNING: skipping {col_name} — download failed: {e}")
            return None, col_name

        with _bbox_lock:
            if tiff_bbox is None:
                tiff_bbox = get_tiff_bbox_wgs84(local_2m)
                print(f"    Tiff bbox (WGS84): {tiff_bbox}")

        print(f"    Resampling {col_name} to 10m...")
        resample_to_10m(local_2m, local_10m)
        os.remove(local_2m)

        if int_bucket is not None:
            tiff_gcs_path = (
                f"{intermediates_prefix}/{city_name}/tiffs/{col_name}_10m.tif"
            )
            print(
                f"    Uploading 10m TIFF -> gs://{intermediates_bucket}/{tiff_gcs_path}"
            )
            int_bucket.blob(tiff_gcs_path).upload_from_filename(local_10m)

        return local_10m, col_name

    def _finish_scenario(col_name, df):
        print(f"    {col_name}: {len(df):,} H3 cells")
        os.remove(tiffs[col_name])

        if int_bucket is not None:
            local_scenario_csv = os.path.join(work_dir, f"_scenario_{col_name}.csv")
            _write_csv(df, local_scenario_csv)
            csv_gcs_path = f"{intermediates_prefix}/{city_name}/csvs/{col_name}.csv"
            print(
                f"    Uploading scenario CSV -> "
                f"gs://{intermediates_bucket}/{csv_gcs_path}"
            )
            int_bucket.blob(csv_gcs_path).upload_from_filename(local_scenario_csv)
            os.remove(local_scenario_csv)

        gc.collect()

    print(
        f"  [preprocess] Processing {len(scenario_mapping)} scenarios "
        f"({MAX_CONCURRENT_SCENARIOS} concurrent)..."
    )
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_SCENARIOS) as executor:
        futures = {
            executor.submit(_process_one_scenario, sf, cn): cn
            for sf, cn in scenario_mapping.items()
        }
        for future in futures:
            local_10m, col_name = future.result()
            if local_10m is not None:
                tiffs[col_name] = local_10m

    if not tiffs:
        raise ValueError(
            f"[preprocess] No scenarios processed successfully for {city_name}"
        )

    scenario_dfs = tiff_to_h3_dataframes(tiffs, n_workers=n_workers)
    with ThreadPoolExecutor(max_workers=MAX_CONCURRENT_SCENARIOS) as executor:
        list(executor.map(_finish_scenario, scenario_dfs, scenario_dfs.values()))

    # Merge all scenarios on (cell_code, h3_res)
    print(f"  [preprocess] Merging {len(scenario_dfs)} scenarios...")
    merged: Optional[pd.DataFrame] = None
    for col_name, df in scenario_dfs.items():
        if merged is None:
            merged = df
        else:
            merged = merged.merge(
                df[["cell_code", "h3_res", col_name]],
                on=["cell_code", "h3_res"],
                how="outer",
            )

    output_path = os.path.join(work_dir, f"{city_name}_max.csv")
    _write_csv(merged, output_path)
    row_count = len(merged)  # type: ignore[arg-type]
    print(f"  [preprocess] Saved {row_count:,} rows -> {output_path}")
    return output_path, tiff_bbox
