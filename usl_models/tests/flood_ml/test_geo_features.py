import sys
import types

import numpy as np
import pytest
import rasterio

from usl_models.flood_ml import geo_features


def _geo(h=40, w=30, channels=9):
    geo = np.zeros((h, w, channels), dtype=np.float32)
    geo[..., 1] = 1.0
    return geo


def test_dem_sink_flat_is_zero():
    geo = _geo()
    geo[..., 0] = 5.0

    sink = geo_features.compute_dem_sink_channel(geo)

    assert sink.shape == (40, 30, 1)
    assert sink.dtype == np.float32
    np.testing.assert_array_equal(sink, 0.0)


def test_dem_sink_marks_the_pit():
    geo = _geo()
    geo[..., 0] = 5.0
    geo[20, 15, 0] = 1.0

    sink = geo_features.compute_dem_sink_channel(geo)[..., 0]

    assert sink.max() == pytest.approx(1.0)
    assert np.unravel_index(sink.argmax(), sink.shape) == (20, 15)


def _write(path, data):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
    ) as f:
        f.write(data.astype(np.float32)[np.newaxis])


def _fake_whitebox(monkeypatch, pointer, accumulation, fail=None):
    calls = {}

    class FakeWhiteboxTools:
        def set_whitebox_dir(self, path):
            calls["dir"] = path

        def set_working_dir(self, path):
            pass

        def set_verbose_mode(self, val):
            pass

        def d8_pointer(self, dem, output, esri_pntr):
            with rasterio.open(dem) as f:
                calls["dem"] = f.read(1)
            if fail == "pointer":
                return 1
            if fail != "pointer-silent":
                _write(output, pointer)
            return 0

        def d8_flow_accumulation(self, i, output, **kwargs):
            calls["acc_kwargs"] = kwargs
            if fail == "accumulation":
                return 1
            if fail != "accumulation-silent":
                _write(output, accumulation)
            return 0

    module = types.ModuleType("whitebox")
    module.WhiteboxTools = FakeWhiteboxTools  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whitebox", module)
    return calls


def test_flow_features_scaling_and_mask(monkeypatch):
    geo = _geo(4, 3)
    geo[..., 0] = np.arange(12, dtype=np.float32).reshape(4, 3)
    geo[0, 0, 1] = 0.0
    pointer = np.full((4, 3), 128.0)
    accumulation = np.full((4, 3), np.e - 1)
    accumulation[3, 2] = np.e**2 - 1
    monkeypatch.setenv("WBT_PATH", "/opt/wbt")
    calls = _fake_whitebox(monkeypatch, pointer, accumulation)

    flow = geo_features.compute_flow_features(geo, cell_size=2.0)

    assert flow.shape == (4, 3, 2)
    assert flow.dtype == np.float32
    assert calls["dir"] == "/opt/wbt"
    assert calls["dem"][0, 0] == 0.0
    assert calls["dem"][3, 2] == 11.0
    assert calls["acc_kwargs"]["out_type"] == "cells"
    np.testing.assert_allclose(flow[1:, :, 0], 128.0 / 255.0)
    assert flow[0, 0, 0] == 0.0
    assert flow[3, 2, 1] == pytest.approx(1.0)
    assert flow[1, 1, 1] == pytest.approx(0.5)
    assert flow[0, 0, 1] == 0.0


@pytest.mark.parametrize(
    "fail", ["pointer", "accumulation", "pointer-silent", "accumulation-silent"]
)
def test_flow_features_raise_on_tool_failure(monkeypatch, fail):
    ones = np.ones((4, 3))
    _fake_whitebox(monkeypatch, ones, ones, fail=fail)

    with pytest.raises(RuntimeError):
        geo_features.compute_flow_features(_geo(4, 3))


def test_flow_features_need_whitebox(monkeypatch):
    monkeypatch.setitem(sys.modules, "whitebox", None)

    with pytest.raises(ImportError):
        geo_features.compute_flow_features(_geo(4, 3))


def test_compute_geospatial_appends_three_channels(monkeypatch):
    ones = np.ones((4, 3))
    _fake_whitebox(monkeypatch, ones, ones)

    geo = geo_features.compute_geospatial(_geo(4, 3))

    assert geo.shape == (4, 3, 12)


def test_build_temporal_v2():
    vec = np.array([0.0, 2.0, 1.0, 0.0], dtype=np.float32)

    t = geo_features.build_temporal_v2(vec)

    assert t.shape == (4, 6)
    assert t.dtype == np.float32
    np.testing.assert_allclose(t[:, 0], vec)
    np.testing.assert_allclose(t[:, 1], [0.0, 2 / 3, 1.0, 1.0])
    np.testing.assert_allclose(t[:, 2], [0.0, 2.0, -1.0, -1.0])
    np.testing.assert_allclose(t[:, 3], np.log1p([0.0, 2.0, 3.0, 3.0]))
    np.testing.assert_allclose(t[:, 4], [0.0, 2.0, 2.0, 2.0])
    np.testing.assert_allclose(t[:, 5], [0.0, 1 / 3, 2 / 3, 1.0])


def test_build_temporal_v2_dry_storm():
    t = geo_features.build_temporal_v2(np.zeros(5, dtype=np.float32))

    np.testing.assert_array_equal(t[:, :5], 0.0)


def test_temporal_windows():
    vec = np.zeros(864, dtype=np.float32)
    vec[:13] = np.arange(1, 14)
    temporal_2d = geo_features.build_temporal_v2(vec)

    windows = geo_features.temporal_windows(vec, 13)

    assert windows.shape == (13, 5, 6)
    assert windows.dtype == np.float32
    np.testing.assert_array_equal(windows[0], 0.0)
    np.testing.assert_array_equal(windows[2, :3], 0.0)
    np.testing.assert_array_equal(windows[2, 3:], temporal_2d[0:2])
    np.testing.assert_array_equal(windows[12], temporal_2d[7:12])
