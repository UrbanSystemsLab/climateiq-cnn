import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, calculate_default_transform, reproject

from usl_lib.prediction import manifest
from prediction.jobs import rasters

import conftest

NODATA = np.float32("nan")


def reference_mosaic_and_reproject(chunk_tifs, output_path, dst_crs="EPSG:4326"):
    """Reference mosaic: chunks on one native grid, bilinear reprojection to WGS84."""
    tile_meta = []
    for f in chunk_tifs:
        with rasterio.open(str(f)) as src:
            tile_meta.append(
                {
                    "path": f,
                    "transform": src.transform,
                    "crs": src.crs,
                    "height": src.height,
                    "width": src.width,
                }
            )

    src_crs = tile_meta[0]["crs"]
    pixel_w = tile_meta[0]["transform"].a
    pixel_h = tile_meta[0]["transform"].e

    lefts = [t["transform"].c for t in tile_meta]
    tops = [t["transform"].f for t in tile_meta]
    rights = [t["transform"].c + t["width"] * pixel_w for t in tile_meta]
    bottoms = [t["transform"].f + t["height"] * pixel_h for t in tile_meta]

    g_left, g_right = min(lefts), max(rights)
    g_top, g_bottom = max(tops), min(bottoms)

    out_w = int(round((g_right - g_left) / pixel_w))
    out_h = int(round((g_top - g_bottom) / abs(pixel_h)))
    mosaic_transform = Affine(pixel_w, 0, g_left, 0, pixel_h, g_top)

    mosaic = np.full((out_h, out_w), np.nan, dtype=np.float32)
    for tm in tile_meta:
        with rasterio.open(str(tm["path"])) as src:
            data = src.read(1)
        th, tw = data.shape
        col_off = int(round((tm["transform"].c - g_left) / pixel_w))
        row_off = int(round((g_top - tm["transform"].f) / abs(pixel_h)))

        r1c, r2c = max(row_off, 0), min(row_off + th, out_h)
        c1c, c2c = max(col_off, 0), min(col_off + tw, out_w)
        tr1, tr2 = r1c - row_off, r2c - row_off
        tc1, tc2 = c1c - col_off, c2c - col_off

        chunk_data = data[tr1:tr2, tc1:tc2]
        valid = np.isfinite(chunk_data)
        mosaic[r1c:r2c, c1c:c2c][valid] = chunk_data[valid]

    dst_crs_obj = rasterio.CRS.from_string(dst_crs)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs,
        dst_crs_obj,
        out_w,
        out_h,
        left=g_left,
        bottom=g_bottom,
        right=g_right,
        top=g_top,
    )
    dst_data = np.full((1, dst_h, dst_w), NODATA, dtype=np.float32)
    reproject(
        source=mosaic[np.newaxis, :, :],
        destination=dst_data,
        src_transform=mosaic_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs_obj,
        resampling=Resampling.bilinear,
        src_nodata=NODATA,
        dst_nodata=NODATA,
    )
    return dst_data, dst_transform


def _chunks() -> list[manifest.Chunk]:
    return [
        manifest.Chunk(
            name=f"chunk_{x}_{y}",
            uri="gs://b/x.npy",
            crc32c="",
            x_ll_corner=conftest.X0 + x * conftest.CHUNK_SIZE * conftest.CELL,
            y_ll_corner=conftest.Y0 + y * conftest.CHUNK_SIZE * conftest.CELL,
        )
        for x in range(3)
        for y in range(2)
    ]


def _write_tifs(tmp_path, chunks) -> list:
    rng = np.random.default_rng(1)
    paths = []
    for c in chunks:
        data = rng.random((conftest.CHUNK_SIZE, conftest.CHUNK_SIZE), np.float32)
        data[:3] = np.nan
        path = tmp_path / f"{c.name}.tif"
        profile = rasters.chunk_profile(
            conftest.CRS, c.x_ll_corner, c.y_ll_corner, conftest.CELL, len(data)
        )
        rasters.write_tif_atomic(path, data, profile)
        paths.append(path)
    return paths


def _grid(chunks):
    return rasters.grid_for(chunks, conftest.CRS, conftest.CELL, conftest.CHUNK_SIZE)


def test_mosaic_matches_reference(tmp_path):
    chunks = _chunks()
    tifs = _write_tifs(tmp_path, chunks)
    out = tmp_path / "mosaic.tif"
    rasters.mosaic_and_reproject(tifs, _grid(chunks), out)
    expected, expected_transform = reference_mosaic_and_reproject(tifs, None)
    with rasterio.open(out) as src:
        got = src.read()
        assert src.crs.to_string() == "EPSG:4326"
        assert src.transform == expected_transform
    np.testing.assert_array_equal(got, expected)
    assert rasters.missing_blocks(out) == 0
    assert list(tmp_path.glob(".*.tmp")) == []


def test_write_rejects_missing_blocks(tmp_path):
    profile = rasters.chunk_profile(conftest.CRS, 0.0, 0.0, conftest.CELL, 600)
    path = tmp_path / "sparse.tif"
    with pytest.raises(OSError, match="9 blocks missing"):
        rasters.write_tif_atomic(
            path, np.full((600, 600), np.nan, np.float32), profile | {"SPARSE_OK": True}
        )
    assert list(tmp_path.iterdir()) == []


def test_grid_keeps_skipped_chunks(tmp_path):
    chunks = _chunks()
    tifs = _write_tifs(tmp_path, chunks)
    edge = [p for p in tifs if p.stem != "chunk_2_1"]
    full, partial = tmp_path / "full.tif", tmp_path / "partial.tif"
    rasters.mosaic_and_reproject(tifs, _grid(chunks), full)
    rasters.mosaic_and_reproject(edge, _grid(chunks), partial)
    with rasterio.open(full) as a, rasterio.open(partial) as b:
        assert (a.width, a.height, a.transform) == (b.width, b.height, b.transform)
        assert np.isnan(b.read(1)).sum() > np.isnan(a.read(1)).sum()
