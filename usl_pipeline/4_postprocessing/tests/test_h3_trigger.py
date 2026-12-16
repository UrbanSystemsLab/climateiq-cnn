import datetime
import time
from unittest import mock

from google.api_core import exceptions
from google.cloud import error_reporting
import functions_framework
import pytest

from postprocessing import breadcrumbs
from postprocessing import entry_points

SRC = "test-climateiq-predictions"
PIPELINE = "h3-bucket"
FOLDER = "USA_CA_Watsonville_Predictions"


def _mosaic(i: int) -> str:
    return (
        f"flood_predictions/{FOLDER}/USA_CA_Watsonville%2FRainfall_Data_{i}.txt/"
        f"{FOLDER}_mosaic_peak_wgs84.tif"
    )


class _Blob:
    def __init__(self, bucket: "_Bucket", name: str):
        self._bucket = bucket
        self.name = name
        self.generation = bucket.objects.get(name)
        self.time_created = bucket.created.get(name)

    def exists(self):
        return self.name in self._bucket.objects

    def upload_from_string(self, data, if_generation_match=None):
        if if_generation_match == 0 and self.exists():
            raise exceptions.PreconditionFailed(self.name)
        self._bucket.counter += 1
        self._bucket.objects[self.name] = self.generation = self._bucket.counter
        self._bucket.created[self.name] = time.monotonic_ns()

    def delete(self, if_generation_match=None):
        if not self.exists():
            raise exceptions.NotFound(self.name)
        del self._bucket.objects[self.name]


class _Bucket:
    def __init__(self):
        self.objects: dict[str, int] = {}
        self.created: dict[str, int] = {}
        self.counter = 0

    def blob(self, name):
        return _Blob(self, name)

    def get_blob(self, name):
        return _Blob(self, name) if name in self.objects else None


class _Client:
    def __init__(self):
        self.buckets: dict[str, _Bucket] = {}

    def bucket(self, name):
        return self.buckets.setdefault(name, _Bucket())


@pytest.fixture
def gcs(monkeypatch):
    client = _Client()
    monkeypatch.setattr(entry_points.storage, "Client", lambda: client)
    monkeypatch.setenv("GCS_BUCKET", PIPELINE)
    return client


@pytest.fixture
def start(monkeypatch):
    mock_start = mock.Mock(return_value="execution")
    monkeypatch.setattr(entry_points, "_start_city_job", mock_start)
    return mock_start


def _upload(gcs, i: int) -> None:
    gcs.bucket(SRC).blob(_mosaic(i)).upload_from_string(b"tif")
    _event(i)


def _event(i: int) -> None:
    entry_points.process_h3_pipeline_on_tiff_upload(
        functions_framework.CloudEvent(
            {"source": "test", "type": "event"},
            data={
                "bucket": SRC,
                "name": _mosaic(i),
                "timeCreated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            },
        )
    )


def _markers(gcs) -> list[str]:
    return sorted(n for n in gcs.bucket(PIPELINE).objects if n.startswith("h3_"))


def test_starts_once_per_mosaic_set(gcs, start):
    for i in range(1, 10):
        _upload(gcs, i)
    start.assert_called_once_with(PIPELINE, SRC, FOLDER)
    gen = gcs.bucket(SRC).objects[_mosaic(9)]
    assert _markers(gcs) == [f"h3_triggers/{SRC}/{FOLDER}/{gen}"]

    _upload(gcs, 4)
    assert start.call_count == 1

    _upload(gcs, 9)
    assert start.call_count == 2


def test_waits_for_all_nine(gcs, start):
    for i in range(1, 9):
        _upload(gcs, i)
    start.assert_not_called()
    assert _markers(gcs) == []


def test_cache_blocks_start(gcs, start):
    for i in range(1, 10):
        gcs.bucket(SRC).blob(_mosaic(i)).upload_from_string(b"tif")
    gcs.bucket(PIPELINE).blob(
        "h3_csv_cache/USA_CA_Watsonville_max.csv"
    ).upload_from_string(b"")
    _event(9)
    start.assert_not_called()


@mock.patch.object(error_reporting, "Client", autospec=True)
def test_failed_start_can_be_retried(_, gcs, start):
    for i in range(1, 9):
        _upload(gcs, i)
    start.side_effect = RuntimeError("quota")
    with pytest.raises(RuntimeError):
        _upload(gcs, 9)
    assert _markers(gcs) == []

    start.side_effect = None
    _event(9)
    assert start.call_count == 2
    assert len(_markers(gcs)) == 1
    _event(9)
    assert start.call_count == 2


def test_city_output_folder_keeps_canonical_names():
    assert breadcrumbs._city_output_folder("USA_TX_Houston", "48") == "USA_TX_Houston"
    assert breadcrumbs._city_output_folder("USA_NY_Manhattan_custom") == (
        "USA_NY_Manhattan_custom"
    )
    assert breadcrumbs._city_output_folder("San Antonio", "48") == "USA_TX_SanAntonio"
    assert breadcrumbs._city_output_folder("Chicago") == "USA_Chicago"
