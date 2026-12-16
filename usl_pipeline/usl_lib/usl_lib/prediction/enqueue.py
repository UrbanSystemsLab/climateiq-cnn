"""Queues a study area for stage 3 prediction by writing its manifest to GCS.

Stage 2 calls `maybe_enqueue` when an area may have become ready. People run
`python -m usl_lib.prediction.enqueue AREA` to queue an area by hand.
"""

import argparse
import datetime
import getpass
import logging
import os
import pathlib
import sys
from typing import Sequence

from google.api_core import exceptions
from google.cloud import firestore
from google.cloud import storage

from usl_lib.prediction import manifest
from usl_lib.shared import area_names
from usl_lib.storage import cloud_storage
from usl_lib.storage import metastore

AUTO_ENQUEUE_ENV = "PREDICTION_AUTO_ENQUEUE"


class NotReady(Exception):
    pass


def _split_gs(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://") or "/" not in uri[5:]:
        raise NotReady(f"Not a gs:// object URI: {uri}")
    bucket, name = uri[5:].split("/", 1)
    return bucket, name


def _scenarios(
    db: firestore.Client,
    storage_client: storage.Client,
    group: str,
    registered_after: datetime.datetime | None,
) -> tuple[manifest.Scenario, ...]:
    names = [
        manifest.config_name(group, i) for i in range(1, manifest.SCENARIO_COUNT + 1)
    ]
    refs = [metastore.FloodScenarioConfig.get_ref(db, n) for n in names]
    docs = {doc.reference.id: doc for doc in db.get_all(refs)}
    scenarios = []
    for index, (name, ref) in enumerate(zip(names, refs), start=1):
        doc = docs.get(ref.id)
        if doc is None or not doc.exists:
            raise NotReady(f"Rainfall config {name} is not recorded")
        config = doc.to_dict() or {}
        uri = config.get("as_vector_gcs_uri")
        duration = config.get("rainfall_duration")
        if not uri or not duration:
            raise NotReady(f"Rainfall config {name} lacks its vector or duration")
        bucket, blob_name = _split_gs(uri)
        blob = storage_client.bucket(bucket).get_blob(blob_name)
        if blob is None:
            raise NotReady(f"Rainfall vector {uri} is missing")
        if registered_after is not None and (
            blob.updated is None or blob.updated < registered_after
        ):
            raise NotReady(f"Rainfall vector {uri} predates the area's registration")
        scenarios.append(
            manifest.Scenario(
                index=index,
                config_name=name,
                uri=uri,
                crc32c=blob.crc32c,
                rainfall_duration=int(duration),
            )
        )
    return tuple(scenarios)


def _chunks(
    db: firestore.Client,
    storage_client: storage.Client,
    study_area: metastore.StudyArea,
    partial_grid: bool = False,
) -> tuple[manifest.Chunk, ...]:
    area = study_area.name
    if not (study_area.chunk_x_count and study_area.chunk_y_count):
        raise NotReady(f"{area} has no chunk counts")
    expected = study_area.chunk_x_count * study_area.chunk_y_count

    docs = list(
        db.collection(metastore.STUDY_AREAS)
        .document(area)
        .collection(metastore.STUDY_AREA_CHUNKS)
        .stream()
    )
    if not docs or len(docs) > expected or (len(docs) < expected and not partial_grid):
        raise NotReady(f"{area} has {len(docs)} chunk records, expected {expected}")

    crcs: dict[str, str] = {}
    chunks = []
    for doc in sorted(docs, key=lambda d: d.id):
        record = doc.to_dict() or {}
        uri = record.get("feature_matrix_path")
        if (
            record.get("state") != metastore.StudyAreaChunkState.FEATURE_MATRIX_READY
            or not uri
        ):
            raise NotReady(f"{area}/{doc.id} is not scaled")
        if record.get("x_ll_corner") is None or record.get("y_ll_corner") is None:
            raise NotReady(f"{area}/{doc.id} has no lower-left corner")
        bucket, name = _split_gs(uri)
        if not crcs:
            crcs = {
                b.name: b.crc32c
                for b in storage_client.list_blobs(bucket, prefix=f"{area}/scaled_")
            }
        if name not in crcs:
            raise NotReady(f"Feature matrix {uri} is missing")
        chunks.append(
            manifest.Chunk(
                name=doc.id,
                uri=uri,
                crc32c=crcs[name],
                x_ll_corner=float(record["x_ll_corner"]),
                y_ll_corner=float(record["y_ll_corner"]),
            )
        )
    return tuple(chunks)


def build_manifest(
    db: firestore.Client,
    storage_client: storage.Client,
    study_area: metastore.StudyArea,
    *,
    request_id: str,
    created_by: str,
    queue_bucket: str,
    replace: bool = False,
    config_group: str | None = None,
    registered_after: datetime.datetime | None = None,
    partial_grid: bool = False,
    now: datetime.datetime | None = None,
) -> manifest.Manifest:
    """Builds and validates the manifest of a study area that finished stage 2.

    Args:
        db: Firestore client.
        storage_client: GCS client.
        study_area: The area's record.
        request_id: Id of the new request.
        created_by: Who is queuing it.
        queue_bucket: The queue the manifest is for.
        replace: Allow replacing existing mosaics.
        config_group: Rainfall config group; defaults to the area's.
        registered_after: Refuse rainfall vectors last written before this time.
        partial_grid: Accept fewer chunk records than the grid has.
        now: Creation time; defaults to the current time.

    Returns:
        The manifest.

    Raises:
        NotReady: The area hasn't finished stage 2, or its records are inconsistent.
    """
    area = study_area.name
    if study_area.state != metastore.StudyAreaState.RESCALING_DONE:
        raise NotReady(f"{area} is in state {study_area.state}")
    if study_area.elevation_min is None or study_area.elevation_max is None:
        raise NotReady(f"{area} has no elevation range")
    if not study_area.chunk_size:
        raise NotReady(f"{area} has no chunk size")

    try:
        group = config_group or manifest.config_group(area)
        result = manifest.Manifest(
            area=area,
            request_id=request_id,
            created_at=(now or datetime.datetime.now(datetime.timezone.utc))
            .astimezone(datetime.timezone.utc)
            .isoformat(),
            created_by=created_by,
            replace=replace,
            crs=study_area.crs,
            cell_size=float(study_area.cell_size),
            chunk_size=int(study_area.chunk_size),
            elevation_min=float(study_area.elevation_min),
            elevation_max=float(study_area.elevation_max),
            output_bucket=manifest.sibling_bucket(
                queue_bucket, manifest.PREDICTIONS_BUCKET_NAME
            ),
            chunks=_chunks(db, storage_client, study_area, partial_grid),
            scenarios=_scenarios(db, storage_client, group, registered_after),
        )
        result.validate(queue_bucket)
    except manifest.ManifestError as e:
        raise NotReady(str(e)) from e
    return result


def write_manifest(
    storage_client: storage.Client, queue_bucket: str, m: manifest.Manifest
) -> bool:
    """Writes the manifest if its request doesn't exist yet.

    Returns:
        False if the request already existed.
    """
    blob = storage_client.bucket(queue_bucket).blob(
        manifest.request_prefix(m.area, m.request_id) + manifest.MANIFEST
    )
    try:
        blob.upload_from_string(
            m.to_json(), content_type="application/json", if_generation_match=0
        )
    except exceptions.PreconditionFailed:
        return False
    return True


def maybe_enqueue(
    db: firestore.Client,
    storage_client: storage.Client,
    area: str,
    *,
    created_by: str,
) -> str | None:
    """Queues an add_area study area once stage 2 is done for its registration.

    Does nothing unless `PREDICTION_AUTO_ENQUEUE` is true. Each registration (upload
    of the area's header.json) is queued at most once, however often this is called.

    Returns:
        The new request id, or None if nothing was queued.
    """
    if os.environ.get(AUTO_ENQUEUE_ENV, "").lower() not in ("1", "true", "yes"):
        return None
    if not area_names.is_canonical_area_name(area):
        return None

    try:
        study_area = metastore.StudyArea.get(db, area)
    except ValueError:
        return None
    if (
        study_area.state != metastore.StudyAreaState.RESCALING_DONE
        or study_area.registration_id is None
        or study_area.registered_at is None
    ):
        return None

    queue_bucket = cloud_storage.PREDICTION_JOBS_BUCKET
    rid = manifest.request_id(study_area.registered_at, study_area.registration_id)
    prefix = manifest.request_prefix(area, rid)
    if storage_client.bucket(queue_bucket).blob(prefix + manifest.MANIFEST).exists():
        return None

    try:
        m = build_manifest(
            db,
            storage_client,
            study_area,
            request_id=rid,
            created_by=created_by,
            queue_bucket=queue_bucket,
            registered_after=study_area.registered_at,
        )
    except NotReady as e:
        logging.info("Not queuing %s for prediction yet: %s", area, e)
        return None

    if not write_manifest(storage_client, queue_bucket, m):
        return None
    logging.info("Queued %s for prediction: gs://%s/%s", area, queue_bucket, prefix)
    return rid


def main(argv: Sequence[str] | None = None) -> int:
    """Queues one study area by hand."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("area")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace existing mosaics. Delete the city's h3_csv_cache entry first, "
        "or stage 4 skips the city.",
    )
    parser.add_argument(
        "--config-group",
        help="Rainfall config group, e.g. Chicago for Chicago_Predictions. "
        "Defaults to <area>_config.",
    )
    parser.add_argument("--queue-bucket", default=cloud_storage.PREDICTION_JOBS_BUCKET)
    parser.add_argument(
        "--partial-grid",
        action="store_true",
        help="Accept an area with records for only some of its grid chunks.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="Write the manifest to this file instead of queueing it, for run-local.",
    )
    args = parser.parse_args(argv)

    db = firestore.Client()
    storage_client = storage.Client()
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        m = build_manifest(
            db,
            storage_client,
            metastore.StudyArea.get(db, args.area),
            request_id=manifest.manual_request_id(now),
            created_by=f"cli:{getpass.getuser()}",
            queue_bucket=args.queue_bucket,
            replace=args.replace,
            config_group=args.config_group,
            partial_grid=args.partial_grid,
            now=now,
        )
    except (NotReady, ValueError) as e:
        print(f"Not queued: {e}", file=sys.stderr)
        return 1

    target = f"gs://{args.queue_bucket}/" + manifest.request_prefix(
        m.area, m.request_id
    )
    print(
        f"{m.area}: {len(m.chunks)} chunks, scenarios "
        f"{[s.rainfall_duration for s in m.scenarios]} steps, "
        f"output gs://{m.output_bucket}/{manifest.output_folder(m.area)}"
    )
    if args.output:
        args.output.write_text(m.to_json())
        print(f"Wrote {args.output}")
        return 0
    if args.dry_run:
        print(f"Dry run; would write {target}{manifest.MANIFEST}")
        return 0
    if not write_manifest(storage_client, args.queue_bucket, m):
        print(f"{target} already exists", file=sys.stderr)
        return 1
    print(f"Queued {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
