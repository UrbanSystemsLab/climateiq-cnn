"""Stage 3 prediction requests: manifest, request ids, queue layout and output names.

Standard library only.
"""

import dataclasses
import datetime
import json
import re

from usl_lib.shared import area_names

SCHEMA_VERSION = 1
SCENARIO_COUNT = 9
MAX_RAINFALL_STEPS = 864

QUEUE_BUCKET_NAME = "climateiq-prediction-jobs"
PREDICTIONS_BUCKET_NAME = "climateiq-predictions"
FEATURE_CHUNKS_BUCKET_NAME = "climateiq-study-area-feature-chunks"

MANIFEST = "manifest.json"
CLAIM = "claim.json"
FINAL = "final.json"

CONFIG_GROUP_SUFFIX = "_config"

_LEGACY_FOLDER_RE = re.compile(r"^(.+?)_Predictions?(?:_.*)?$")
_REQUEST_ID_RE = re.compile(r"^\d{8}T\d{6}Z-(?:g\d+|manual)$")
_CHUNK_NAME_RE = re.compile(r"^chunk_\d+_\d+$")


class ManifestError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class Chunk:
    name: str
    uri: str
    crc32c: str
    x_ll_corner: float
    y_ll_corner: float


@dataclasses.dataclass(frozen=True)
class Scenario:
    index: int
    config_name: str
    uri: str
    crc32c: str
    rainfall_duration: int


@dataclasses.dataclass(frozen=True)
class Manifest:
    """Everything the Torch jobs need to predict one study area.

    Attributes:
        area: Study area name.
        request_id: See `request_id` and `manual_request_id`.
        created_at: ISO 8601 UTC time the manifest was built.
        created_by: The writer, e.g. a function name or `cli:<user>`.
        replace: Whether existing mosaics may be replaced.
        crs: The area's CRS, as in the study area record.
        cell_size: Metres per cell.
        chunk_size: Cells per chunk side.
        elevation_min: Elevation used to unscale feature channel 0.
        elevation_max: Elevation used to unscale feature channel 0.
        output_bucket: Bucket the mosaics are published to.
        chunks: Scaled feature chunks, with their crc32c.
        scenarios: The 9 rainfall scenarios, with their crc32c.
        schema: Manifest schema version.
    """

    area: str
    request_id: str
    created_at: str
    created_by: str
    replace: bool
    crs: str | None
    cell_size: float
    chunk_size: int
    elevation_min: float
    elevation_max: float
    output_bucket: str
    chunks: tuple[Chunk, ...]
    scenarios: tuple[Scenario, ...]
    schema: int = SCHEMA_VERSION

    def to_json(self) -> str:
        """Serialises the manifest."""
        return json.dumps(dataclasses.asdict(self), indent=1, sort_keys=True)

    @classmethod
    def from_json(cls, text: str | bytes) -> "Manifest":
        """Parses a manifest written by `to_json`.

        Raises:
            ManifestError: The text isn't a manifest of this schema.
        """
        try:
            data = json.loads(text)
            if data.get("schema") != SCHEMA_VERSION:
                raise ManifestError(f"Unsupported manifest schema {data.get('schema')}")
            data["chunks"] = tuple(Chunk(**c) for c in data["chunks"])
            data["scenarios"] = tuple(Scenario(**s) for s in data["scenarios"])
            return cls(**data)
        except (TypeError, KeyError, AttributeError, json.JSONDecodeError) as e:
            raise ManifestError(f"Malformed manifest: {e}") from e

    def validate(self, queue_bucket: str) -> None:
        """Checks the manifest is safe to run from the given queue bucket.

        Raises:
            ManifestError: A check failed.
        """
        output_location(self.area)
        if "chunk" in self.area.lower():
            raise ManifestError(
                f"Area {self.area!r} contains 'chunk'; stage 4 skips such mosaics"
            )
        if not _REQUEST_ID_RE.match(self.request_id):
            raise ManifestError(f"Bad request id {self.request_id!r}")
        if self.cell_size <= 0 or self.chunk_size <= 0:
            raise ManifestError("cell_size and chunk_size must be positive")
        if not self.elevation_max > self.elevation_min:
            raise ManifestError("elevation_max must exceed elevation_min")

        indices = [s.index for s in self.scenarios]
        if indices != list(range(1, SCENARIO_COUNT + 1)):
            raise ManifestError(f"Expected scenarios 1..{SCENARIO_COUNT}: {indices}")
        for s in self.scenarios:
            if not 0 < s.rainfall_duration <= MAX_RAINFALL_STEPS:
                raise ManifestError(
                    f"Scenario {s.index} rainfall_duration {s.rainfall_duration}"
                )

        if not self.chunks:
            raise ManifestError("No chunks")
        names = [c.name for c in self.chunks]
        if len(set(names)) != len(names):
            raise ManifestError("Duplicate chunk names")
        for name in names:
            if not _CHUNK_NAME_RE.match(name):
                raise ManifestError(f"Bad chunk name {name!r}")

        inputs = f"gs://{sibling_bucket(queue_bucket, FEATURE_CHUNKS_BUCKET_NAME)}/"
        for uri in [c.uri for c in self.chunks] + [s.uri for s in self.scenarios]:
            if not uri.startswith(inputs):
                raise ManifestError(f"Input {uri} is not in {inputs}")
        expected_output = sibling_bucket(queue_bucket, PREDICTIONS_BUCKET_NAME)
        if self.output_bucket != expected_output:
            raise ManifestError(
                f"Output bucket {self.output_bucket} must be {expected_output}"
            )


def sibling_bucket(queue_bucket: str, name: str) -> str:
    """Returns `name` with the queue bucket's environment prefix (e.g. `test-`)."""
    if not queue_bucket.endswith(QUEUE_BUCKET_NAME):
        raise ManifestError(f"{queue_bucket} is not a prediction queue bucket")
    return queue_bucket[: -len(QUEUE_BUCKET_NAME)] + name


def output_location(area: str) -> tuple[str, str]:
    """Returns stage 4's (city folder, config prefix) for an area.

    Canonical names give (`<area>_Predictions`, `<area>`). Older areas named like
    `Chicago_Predictions` give (`Chicago_Predictions`, `Chicago`).

    Raises:
        ManifestError: The name fits neither form.
    """
    if area_names.is_canonical_area_name(area):
        return f"{area}_Predictions", area
    match = _LEGACY_FOLDER_RE.match(area)
    if match is None or "/" in area:
        raise ManifestError(f"No stage 4 naming for area {area!r}")
    return area, match.group(1)


def mosaic_object(area: str, index: int) -> str:
    """Returns the object name of an area's mosaic for scenario `index`."""
    folder, prefix = output_location(area)
    return (
        f"flood_predictions/{folder}/{prefix}%2FRainfall_Data_{index}.txt/"
        f"{folder}_mosaic_peak_wgs84.tif"
    )


def output_folder(area: str) -> str:
    """Returns the folder holding all of an area's mosaics, with a trailing slash."""
    return f"flood_predictions/{output_location(area)[0]}/"


def config_group(area: str) -> str:
    """Returns the rainfall config group name of an area."""
    if area_names.is_canonical_area_name(area):
        return area + CONFIG_GROUP_SUFFIX
    return output_location(area)[1]


def config_name(group: str, index: int) -> str:
    """Returns the rainfall config name (before Firestore ID quoting)."""
    return f"{group}/Rainfall_Data_{index}.txt"


def area_of_config_group(group: str) -> str | None:
    """Returns the canonical area a `<area>_config` group belongs to, else None."""
    if not group.endswith(CONFIG_GROUP_SUFFIX):
        return None
    area = group[: -len(CONFIG_GROUP_SUFFIX)]
    return area if area_names.is_canonical_area_name(area) else None


def _utc(t: datetime.datetime) -> str:
    if t.tzinfo is None:
        raise ValueError("Timestamps must be timezone-aware")
    return t.astimezone(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def request_id(registered_at: datetime.datetime, registration_id: str) -> str:
    """Returns the request id for an area registration (header.json upload)."""
    return f"{_utc(registered_at)}-g{registration_id}"


def manual_request_id(now: datetime.datetime) -> str:
    """Returns the request id for a request made by hand."""
    return f"{_utc(now)}-manual"


def request_prefix(area: str, rid: str) -> str:
    """Returns the queue folder of a request, with a trailing slash."""
    return f"requests/{area}/{rid}/"
