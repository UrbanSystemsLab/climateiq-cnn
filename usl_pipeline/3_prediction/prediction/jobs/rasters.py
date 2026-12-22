"""Chunk GeoTIFFs and the WGS84 mosaic of a scenario."""

import dataclasses
import math
import os
import pathlib
import tempfile
from typing import Sequence

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, calculate_default_transform, reproject

from usl_lib.prediction import manifest

NODATA = np.float32("nan")
OUTPUT_CRS = "EPSG:4326"


def chunk_transform(x_ll: float, y_ll: float, cell_size: float, size: int) -> Affine:
    """Affine transform of a chunk whose lower-left corner is (x_ll, y_ll)."""
    return Affine(cell_size, 0, x_ll, 0, -cell_size, y_ll + size * cell_size)


def chunk_profile(
    crs: str | None, x_ll: float, y_ll: float, cell_size: float, size: int
) -> dict:
    """Single-band float32 GeoTIFF profile of a chunk in its native CRS."""
    return {
        "driver": "GTiff",
        "height": size,
        "width": size,
        "count": 1,
        "dtype": "float32",
        "crs": rasterio.CRS.from_string(crs) if crs else None,
        "transform": chunk_transform(x_ll, y_ll, cell_size, size),
        "nodata": NODATA,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }


def _tmp_beside(path: pathlib.Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    return tmp


def missing_blocks(path: str | pathlib.Path) -> int:
    """Number of band 1 blocks that have no bytes in the file."""
    with rasterio.open(str(path)) as src:
        bh, bw = src.block_shapes[0]
        nx, ny = math.ceil(src.width / bw), math.ceil(src.height / bh)
        return sum(
            1
            for y in range(ny)
            for x in range(nx)
            if not int(src.get_tag_item(f"BLOCK_SIZE_{x}_{y}", "TIFF", bidx=1) or 0)
        )


def write_tif_atomic(path: pathlib.Path, data: np.ndarray, profile: dict) -> None:
    """Writes a GeoTIFF that appears only once complete.

    Raises:
        OSError: GDAL dropped blocks while writing.
    """
    tmp = _tmp_beside(path)
    try:
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(data.astype(np.float32, copy=False), 1)
        missing = missing_blocks(tmp)
        if missing:
            raise OSError(f"{path}: {missing} blocks missing after write")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@dataclasses.dataclass(frozen=True)
class Grid:
    crs: str | None
    transform: Affine
    width: int
    height: int
    left: float
    right: float
    top: float
    bottom: float


def grid_for(
    chunks: Sequence[manifest.Chunk], crs: str | None, cell_size: float, size: int
) -> Grid:
    """The native-CRS grid covering every chunk, with or without a TIF."""
    transforms = [
        chunk_transform(c.x_ll_corner, c.y_ll_corner, cell_size, size) for c in chunks
    ]
    pixel_w = transforms[0].a
    pixel_h = transforms[0].e
    g_left = min(t.c for t in transforms)
    g_right = max(t.c + size * pixel_w for t in transforms)
    g_top = max(t.f for t in transforms)
    g_bottom = min(t.f + size * pixel_h for t in transforms)
    return Grid(
        crs=crs,
        transform=Affine(pixel_w, 0, g_left, 0, pixel_h, g_top),
        width=int(round((g_right - g_left) / pixel_w)),
        height=int(round((g_top - g_bottom) / abs(pixel_h))),
        left=g_left,
        right=g_right,
        top=g_top,
        bottom=g_bottom,
    )


def mosaic_and_reproject(
    chunk_tifs: Sequence[pathlib.Path],
    grid: Grid,
    output_path: pathlib.Path,
    dst_crs: str = OUTPUT_CRS,
) -> None:
    """Places chunk TIFs on the grid, reprojects to `dst_crs`, writes atomically."""
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    pixel_w = grid.transform.a
    pixel_h = grid.transform.e
    mosaic = np.full((grid.height, grid.width), np.nan, dtype=np.float32)

    for path in chunk_tifs:
        with rasterio.open(str(path)) as src:
            data = src.read(1)
            transform = src.transform
        th, tw = data.shape
        col_off = int(round((transform.c - grid.left) / pixel_w))
        row_off = int(round((grid.top - transform.f) / abs(pixel_h)))

        r1c, r2c = max(row_off, 0), min(row_off + th, grid.height)
        c1c, c2c = max(col_off, 0), min(col_off + tw, grid.width)
        tr1, tr2 = r1c - row_off, r2c - row_off
        tc1, tc2 = c1c - col_off, c2c - col_off

        chunk_data = data[tr1:tr2, tc1:tc2]
        valid = np.isfinite(chunk_data)
        mosaic[r1c:r2c, c1c:c2c][valid] = chunk_data[valid]
        del data

    src_crs = rasterio.CRS.from_string(grid.crs) if grid.crs else None
    dst_crs_obj = rasterio.CRS.from_string(dst_crs)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs,
        dst_crs_obj,
        grid.width,
        grid.height,
        left=grid.left,
        bottom=grid.bottom,
        right=grid.right,
        top=grid.top,
    )

    dst_data = np.full((1, dst_h, dst_w), NODATA, dtype=np.float32)
    reproject(
        source=mosaic[np.newaxis, :, :],
        destination=dst_data,
        src_transform=grid.transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs_obj,
        resampling=Resampling.bilinear,
        src_nodata=NODATA,
        dst_nodata=NODATA,
        num_threads=threads,
    )
    del mosaic

    dst_profile = {
        "driver": "GTiff",
        "height": dst_h,
        "width": dst_w,
        "count": 1,
        "dtype": "float32",
        "crs": dst_crs_obj,
        "transform": dst_transform,
        "nodata": NODATA,
        "compress": "deflate",
        "predictor": 3,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "BIGTIFF": "IF_SAFER",
        "NUM_THREADS": threads,
    }
    write_tif_atomic(output_path, dst_data[0], dst_profile)
