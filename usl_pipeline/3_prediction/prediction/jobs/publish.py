"""The publish job: mosaic the 9 scenarios, upload them in order, end the request.

Stage 4 starts when mosaic 9 lands next to mosaics 1..8.
"""

import concurrent.futures
import logging
from typing import Sequence

from usl_lib.prediction import manifest
from prediction.orchestrator import queue
from prediction.jobs import rasters
from prediction.orchestrator import rundir
from prediction.orchestrator import store as store_lib

log = logging.getLogger(__name__)

REQUEST_KEY = "ciq-request"
MODEL_KEY = "ciq-model"
ALL_SCENARIOS = tuple(range(1, manifest.SCENARIO_COUNT + 1))


def build_mosaics(
    run_dir: rundir.RunDir, scenarios: Sequence[int] = ALL_SCENARIOS
) -> None:
    """Writes `mosaic/<N>.tif` for each scenario that lacks one."""
    m = run_dir.manifest()
    grid = rasters.grid_for(m.chunks, m.crs, m.cell_size, m.chunk_size)
    for i in scenarios:
        path = run_dir.mosaic_dir / f"{i}.tif"
        if path.exists():
            continue
        tifs = sorted(run_dir.out_dir(i).glob("*.tif"))
        rasters.mosaic_and_reproject(tifs, grid, path)
        log.info("Scenario %d: mosaic of %d chunks", i, len(tifs))


def upload_mosaics(
    store: store_lib.Store, run_dir: rundir.RunDir, model_id: str | None
) -> dict[int, int]:
    """Uploads mosaics 1..9 in order; with `replace`, first deletes the old mosaic 9.

    Mosaics this request already uploaded are skipped, so a rerun resumes.

    Returns:
        Generation of each uploaded mosaic.

    Raises:
        store_lib.Conflict: Someone else wrote a mosaic meanwhile.
    """
    m = run_dir.manifest()
    bucket = m.output_bucket
    ours = {REQUEST_KEY: m.request_id, MODEL_KEY: model_id or ""}

    def stat(i: int) -> store_lib.ObjectInfo | None:
        return store.stat(bucket, manifest.mosaic_object(m.area, i))

    last = stat(manifest.SCENARIO_COUNT)
    if last is not None and last.metadata.get(REQUEST_KEY) != m.request_id:
        if not m.replace:
            raise store_lib.Conflict(f"gs://{bucket}/{last.name} exists")
        if not store.delete(bucket, last.name, generation=last.generation):
            raise store_lib.Conflict(f"gs://{bucket}/{last.name} changed")
        log.info("Deleted the old gs://%s/%s", bucket, last.name)

    generations = {}

    def upload(i: int) -> None:
        name = manifest.mosaic_object(m.area, i)
        info = stat(i)
        if info is not None and info.metadata.get(REQUEST_KEY) == m.request_id:
            generations[i] = info.generation
            return
        if info is not None and not m.replace:
            raise store_lib.Conflict(f"gs://{bucket}/{name} exists")
        uploaded = store.upload(
            run_dir.mosaic_dir / f"{i}.tif",
            bucket,
            name,
            metadata=ours,
            if_generation_match=info.generation if info else 0,
        )
        generations[i] = uploaded.generation
        log.info("Uploaded gs://%s/%s", bucket, name)

    with concurrent.futures.ThreadPoolExecutor(manifest.SCENARIO_COUNT - 1) as pool:
        list(pool.map(upload, range(1, manifest.SCENARIO_COUNT)))
    upload(manifest.SCENARIO_COUNT)
    return generations


def run(run_dir: rundir.RunDir, store: store_lib.Store) -> int:
    """Runs the publish job. Returns the process exit code."""
    m = run_dir.manifest()
    state = run_dir.load_state()
    qb = state["queue_bucket"]
    ref = queue.RequestRef(m.area, m.request_id)

    plan = run_dir.missing_work()
    if plan.prep or plan.scenarios:
        log.error("Work still missing: %s", plan)
        return 1
    if qb is None:
        build_mosaics(run_dir)
        log.info("Dry run: mosaics in %s, nothing uploaded", run_dir.mosaic_dir)
        return 0

    def still_wanted() -> bool:
        if queue.read_final(store, qb, ref) is not None:
            log.warning("%s already ended; not publishing", ref)
            return False
        if queue.newer_request_exists(store, qb, ref):
            queue.finalize(
                store,
                qb,
                ref,
                queue.SUPERSEDED,
                by="publish",
                reason="Newer request queued",
            )
            log.warning("%s superseded; not publishing", ref)
            return False
        return True

    if not still_wanted():
        return 0
    build_mosaics(run_dir)
    if not still_wanted():
        return 0

    try:
        generations = upload_mosaics(store, run_dir, state.get("model_id"))
    except store_lib.Conflict as e:
        reason = f"Mosaic changed by someone else during publish: {e}"
        run_dir.write_fatal(reason)
        log.error("%s", reason)
        return 1

    queue.upload_logs(store, qb, ref, run_dir.logs_dir)
    queue.finalize(
        store,
        qb,
        ref,
        queue.PUBLISHED,
        by="publish",
        extra={
            "model_id": state.get("model_id"),
            "output": f"gs://{m.output_bucket}/{manifest.output_folder(m.area)}",
            "generations": {str(i): g for i, g in generations.items()},
        },
    )
    run_dir.clean()
    log.info("%s published", ref)
    return 0
