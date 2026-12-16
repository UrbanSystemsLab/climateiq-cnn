import dataclasses
import datetime

import pytest

from usl_lib.prediction import manifest

Q = "test-climateiq-prediction-jobs"
FEATURES = "gs://test-climateiq-study-area-feature-chunks"


def make_manifest(area="USA_CA_Watsonville", **overrides) -> manifest.Manifest:
    group = manifest.config_group(area)
    fields = dict(
        area=area,
        request_id="20261203T101500Z-g1733220900123456",
        created_at="2026-12-03T10:20:00+00:00",
        created_by="test",
        replace=False,
        crs="EPSG:32610",
        cell_size=2.0,
        chunk_size=1000,
        elevation_min=-1.5,
        elevation_max=120.0,
        output_bucket="test-climateiq-predictions",
        chunks=tuple(
            manifest.Chunk(
                name=f"chunk_{x}_{y}",
                uri=f"{FEATURES}/{area}/scaled_chunk_{x}_{y}.npy",
                crc32c="AAAAAA==",
                x_ll_corner=600000.0 + 2000 * x,
                y_ll_corner=4080000.0 - 2000 * y,
            )
            for x in range(2)
            for y in range(2)
        ),
        scenarios=tuple(
            manifest.Scenario(
                index=i,
                config_name=manifest.config_name(group, i),
                uri=f"{FEATURES}/rainfall/{group}/Rainfall_Data_{i}.npy",
                crc32c="BBBBBB==",
                rainfall_duration=13 if i <= 3 else 25 if i <= 5 else 37,
            )
            for i in range(1, 10)
        ),
    )
    fields.update(overrides)
    return manifest.Manifest(**fields)  # type: ignore[arg-type]


def test_round_trip():
    m = make_manifest()

    assert manifest.Manifest.from_json(m.to_json()) == m


def test_valid_manifest_passes():
    make_manifest().validate(Q)
    make_manifest(area="USA_NY_Manhattan_custom").validate(Q)


def test_legacy_area_passes():
    make_manifest(area="Chicago_Predictions").validate(Q)


@pytest.mark.parametrize("text", ["{}", '{"schema": 2}', "not json", '{"schema": 1}'])
def test_from_json_rejects(text):
    with pytest.raises(manifest.ManifestError):
        manifest.Manifest.from_json(text)


def _with(m, **changes):
    return dataclasses.replace(m, **changes)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: _with(m, area="Chicago"),
        lambda m: _with(m, area="USA_XX_Chunkville"),
        lambda m: _with(m, request_id="latest"),
        lambda m: _with(m, cell_size=0.0),
        lambda m: _with(m, elevation_max=-1.5),
        lambda m: _with(m, scenarios=m.scenarios[:8]),
        lambda m: _with(m, scenarios=m.scenarios[1:] + m.scenarios[:1]),
        lambda m: _with(
            m,
            scenarios=(dataclasses.replace(m.scenarios[0], rainfall_duration=0),)
            + m.scenarios[1:],
        ),
        lambda m: _with(
            m,
            scenarios=(dataclasses.replace(m.scenarios[0], rainfall_duration=865),)
            + m.scenarios[1:],
        ),
        lambda m: _with(m, chunks=()),
        lambda m: _with(m, chunks=m.chunks + m.chunks[:1]),
        lambda m: _with(
            m, chunks=(dataclasses.replace(m.chunks[0], name="x"),) + m.chunks[1:]
        ),
        lambda m: _with(
            m,
            chunks=(
                dataclasses.replace(
                    m.chunks[0],
                    uri="gs://climateiq-study-area-feature-chunks/a/x.npy",
                ),
            )
            + m.chunks[1:],
        ),
        lambda m: _with(m, output_bucket="climateiq-predictions"),
    ],
)
def test_validate_rejects(change):
    with pytest.raises(manifest.ManifestError):
        change(make_manifest()).validate(Q)


def test_validate_rejects_unknown_queue():
    with pytest.raises(manifest.ManifestError):
        make_manifest().validate("some-bucket")


def test_prod_queue_needs_prod_buckets():
    m = make_manifest()
    with pytest.raises(manifest.ManifestError):
        m.validate("climateiq-prediction-jobs")

    prod = dataclasses.replace(
        m,
        output_bucket="climateiq-predictions",
        chunks=tuple(
            dataclasses.replace(c, uri=c.uri.replace("gs://test-", "gs://"))
            for c in m.chunks
        ),
        scenarios=tuple(
            dataclasses.replace(s, uri=s.uri.replace("gs://test-", "gs://"))
            for s in m.scenarios
        ),
    )
    prod.validate("climateiq-prediction-jobs")


def test_sibling_bucket():
    assert (
        manifest.sibling_bucket(Q, manifest.PREDICTIONS_BUCKET_NAME)
        == "test-climateiq-predictions"
    )
    assert (
        manifest.sibling_bucket("climateiq-prediction-jobs", "climateiq-predictions")
        == "climateiq-predictions"
    )


@pytest.mark.parametrize(
    "area, folder, prefix",
    [
        ("USA_TX_Houston", "USA_TX_Houston_Predictions", "USA_TX_Houston"),
        (
            "USA_NY_Manhattan_custom",
            "USA_NY_Manhattan_custom_Predictions",
            "USA_NY_Manhattan_custom",
        ),
        ("Chicago_Predictions", "Chicago_Predictions", "Chicago"),
        ("NYC_Predictions_Updated", "NYC_Predictions_Updated", "NYC"),
    ],
)
def test_output_location(area, folder, prefix):
    assert manifest.output_location(area) == (folder, prefix)


def test_mosaic_object():
    assert manifest.mosaic_object("USA_TX_Houston", 4) == (
        "flood_predictions/USA_TX_Houston_Predictions/"
        "USA_TX_Houston%2FRainfall_Data_4.txt/"
        "USA_TX_Houston_Predictions_mosaic_peak_wgs84.tif"
    )
    assert manifest.mosaic_object("Chicago_Predictions", 9) == (
        "flood_predictions/Chicago_Predictions/Chicago%2FRainfall_Data_9.txt/"
        "Chicago_Predictions_mosaic_peak_wgs84.tif"
    )
    assert (
        manifest.output_folder("USA_TX_Houston")
        == "flood_predictions/USA_TX_Houston_Predictions/"
    )


def test_config_groups():
    assert manifest.config_group("USA_TX_Houston") == "USA_TX_Houston_config"
    assert manifest.config_group("Chicago_Predictions") == "Chicago"
    assert manifest.area_of_config_group("USA_TX_Houston_config") == "USA_TX_Houston"
    assert manifest.area_of_config_group("Chicago") is None
    assert manifest.area_of_config_group("Atlanta_config") is None
    assert manifest.config_name("Chicago", 3) == "Chicago/Rainfall_Data_3.txt"


def test_request_ids_sort_by_time():
    t1 = datetime.datetime(2026, 12, 3, 10, 15, tzinfo=datetime.timezone.utc)
    t2 = datetime.datetime(
        2026, 12, 3, 6, 16, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
    )

    auto = manifest.request_id(t1, "1733220900123456")
    manual = manifest.manual_request_id(t2)

    assert auto == "20261203T101500Z-g1733220900123456"
    assert manual == "20261203T111600Z-manual"
    assert sorted([manual, auto]) == [auto, manual]
    assert manifest.request_prefix("A", auto) == f"requests/A/{auto}/"


def test_request_id_needs_timezone():
    with pytest.raises(ValueError):
        manifest.manual_request_id(datetime.datetime(2026, 12, 3))
