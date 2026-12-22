"""One poller pass: claim queued requests, submit their jobs, follow them up.

Cron runs `python -m prediction poll` every 15 minutes on a Torch login node.
"""

import collections
import datetime
import getpass
import logging
import os
import pathlib
import socket
import subprocess

from usl_lib.prediction import manifest
from prediction.orchestrator import config as config_lib
from prediction.orchestrator import queue
from prediction.orchestrator import rundir
from prediction.orchestrator import slurm
from prediction.orchestrator import store as store_lib

DEPENDENCY_NEVER_SATISFIED = "DependencyNeverSatisfied"
IMAGE_JOB = "ciq-image"


def _git_sha(code_dir) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(code_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _owner() -> str:
    return f"{getpass.getuser()}@{socket.gethostname()}:{os.getpid()}"


def _jobs_of(cfg: config_lib.Config, ref: queue.RequestRef, jobs) -> list[slurm.Job]:
    base = queue.job_base(cfg.queue_bucket, ref) + "-"
    return [j for j in jobs if j.name.startswith(base)]


def _cancel(jobs: list[slurm.Job]) -> None:
    slurm.cancel(sorted({j.job_id.split("_")[0] for j in jobs}))


def _image_ready(
    cfg: config_lib.Config, jobs: list[slurm.Job], log: logging.Logger
) -> bool:
    """Whether the job image exists. If not, submits a job that pulls it."""
    if pathlib.Path(cfg.image).exists():
        return True
    if not any(j.name == IMAGE_JOB for j in jobs):
        cfg.root.mkdir(parents=True, exist_ok=True)
        job_id = slurm.submit(
            cfg.slurm_dir / "image.sbatch",
            [config_lib.IMAGE_URI, cfg.image],
            name=IMAGE_JOB,
            account=cfg.account,
            output=str(cfg.root / "%x-%j.out"),
        )
        log.warning("%s is missing; job %s pulls it", cfg.image, job_id)
    return False


def _stop_ended(
    cfg: config_lib.Config,
    store: store_lib.Store,
    ref: queue.RequestRef,
    jobs: list[slurm.Job],
) -> None:
    """Cancels an ended request's jobs, except a published one's exiting publish job."""
    mine = _jobs_of(cfg, ref, jobs)
    if not mine:
        return
    final = queue.read_final(store, cfg.queue_bucket, ref) or {}
    if final.get("state") != queue.PUBLISHED:
        _cancel(mine)


def submit_chain(
    cfg: config_lib.Config,
    run: rundir.RunDir,
    plan: rundir.Plan,
    base: str,
    image: str,
) -> dict[str, str]:
    """Submits the missing steps, each after the previous one succeeds.

    Every submission is recorded in state.json as soon as it happens.
    """
    state = run.load_state()
    jobs: dict[str, str] = {}
    state["attempts"].append(
        {
            "n": len(state["attempts"]) + 1,
            "at": queue.now_utc().isoformat(),
            "prep": plan.prep,
            "scenarios": list(plan.scenarios),
            "jobs": jobs,
        }
    )
    run.save_state(state)

    args = [str(run.path), image]
    logs = run.logs_dir
    after = None
    if plan.prep:
        after = jobs["prep"] = slurm.submit(
            cfg.slurm_dir / "prep.sbatch",
            args,
            name=f"{base}-prep",
            account=cfg.account,
            output=str(logs / "%x-%j.out"),
        )
        run.save_state(state)
    steps = {s.index: s.rainfall_duration for s in run.manifest().scenarios}
    preds = []
    for i in sorted(plan.scenarios, key=lambda i: steps[i], reverse=True):
        jobs[f"pred-{i}"] = slurm.submit(
            cfg.slurm_dir / "pred.sbatch",
            args,
            name=f"{base}-pred",
            account=cfg.account,
            output=str(logs / "%x-%A_%a.out"),
            array=str(i),
            after_ok=after,
            constraint=cfg.gpu_constraint,
        )
        run.save_state(state)
        preds.append(jobs[f"pred-{i}"])
    jobs["pub"] = slurm.submit(
        cfg.slurm_dir / "publish.sbatch",
        args,
        name=f"{base}-pub",
        account=cfg.account,
        output=str(logs / "%x-%j.out"),
        after_ok=":".join(preds) or after,
    )
    run.save_state(state)
    return jobs


DRY_RUNS = "dry-runs"


def start_dry_run(cfg: config_lib.Config, manifest_json: str) -> rundir.RunDir:
    """Submits a request's job chain for a manifest file, outside the queue.

    The jobs write to `<root>/dry-runs/<area>/<UTC time>/`; publish stops after
    the mosaics.
    """
    m = manifest.Manifest.from_json(manifest_json)
    m.validate(cfg.queue_bucket)
    stamp = queue.now_utc().strftime("%Y%m%dT%H%M%SZ")
    run = rundir.RunDir(cfg.root / DRY_RUNS / m.area / stamp)
    run.ensure(
        manifest_json,
        {
            "at": queue.now_utc().isoformat(),
            "by": _owner(),
            "poller_sha": _git_sha(cfg.code_dir),
            "image": cfg.image,
            "model_id": cfg.model_id,
            "models_bucket": cfg.models_bucket,
            "queue_bucket": None,
            "run_dir": str(run.path),
            "attempts": [],
        },
    )
    submit_chain(cfg, run, run.missing_work(), f"ciq-dry-{m.area}", cfg.image)
    return run


def _start(
    cfg: config_lib.Config,
    store: store_lib.Store,
    ref: queue.RequestRef,
    log: logging.Logger,
) -> bool:
    try:
        m, text = queue.read_manifest(store, cfg.queue_bucket, ref)
        m.validate(cfg.queue_bucket)
    except manifest.ManifestError as e:
        queue.finalize(
            store, cfg.queue_bucket, ref, queue.FAILED, by="poller", reason=str(e)
        )
        log.error("%s: invalid manifest: %s", ref, e)
        return False

    existing = {
        info.name
        for info in store.list(m.output_bucket, manifest.output_folder(m.area))
    }
    taken = [
        i
        for i in range(1, manifest.SCENARIO_COUNT + 1)
        if manifest.mosaic_object(m.area, i) in existing
    ]
    if taken and not m.replace:
        reason = (
            f"Mosaics {taken} already exist in gs://{m.output_bucket}. To predict "
            "again, enqueue with --replace."
        )
        queue.finalize(
            store, cfg.queue_bucket, ref, queue.FAILED, by="poller", reason=reason
        )
        log.error("%s: %s", ref, reason)
        return False

    run = rundir.RunDir.for_request(cfg.root, m.area, m.request_id)
    base = queue.job_base(cfg.queue_bucket, ref)
    doc = {
        "at": queue.now_utc().isoformat(),
        "by": _owner(),
        "poller_sha": _git_sha(cfg.code_dir),
        "image": cfg.image,
        "model_id": cfg.model_id,
        "models_bucket": cfg.models_bucket,
        "queue_bucket": cfg.queue_bucket,
        "run_dir": str(run.path),
        "job_base": base,
    }
    if not queue.claim(store, cfg.queue_bucket, ref, doc):
        return False
    run.ensure(text, {**doc, "attempts": []})
    jobs = submit_chain(cfg, run, run.missing_work(), base, cfg.image)
    log.info("%s: claimed, submitted %s", ref, jobs)
    return True


def _follow_up(
    cfg: config_lib.Config,
    store: store_lib.Store,
    ref: queue.RequestRef,
    jobs: list[slurm.Job],
    log: logging.Logger,
) -> None:
    mine = _jobs_of(cfg, ref, jobs)
    if mine:
        if all(j.reason == DEPENDENCY_NEVER_SATISFIED for j in mine):
            _cancel(mine)
            log.warning("%s: cancelled jobs whose dependencies failed", ref)
        return

    qb = cfg.queue_bucket
    claim = queue.read_json(store, qb, ref.object(manifest.CLAIM))
    _, text = queue.read_manifest(store, qb, ref)
    run = rundir.RunDir(claim["run_dir"])
    run.ensure(text, {**claim, "attempts": []})

    reason = run.fatal_reason()
    if reason is not None:
        queue.upload_logs(store, qb, ref, run.logs_dir)
        queue.finalize(store, qb, ref, queue.FAILED, by="poller", reason=reason)
        log.error("%s: failed: %s", ref, reason)
        return

    plan = run.missing_work()
    # An attempt without jobs means sbatch failed, not the run.
    attempts = sum(1 for a in run.load_state()["attempts"] if a["jobs"])
    if attempts >= cfg.max_attempts:
        reason = (
            f"Gave up after {attempts} submissions; prep done: {not plan.prep}, "
            f"scenarios not done: {list(plan.scenarios)}. See logs/{ref}/."
        )
        queue.upload_logs(store, qb, ref, run.logs_dir)
        queue.finalize(store, qb, ref, queue.FAILED, by="poller", reason=reason)
        log.error("%s: %s", ref, reason)
        return

    jobs_submitted = submit_chain(cfg, run, plan, claim["job_base"], claim["image"])
    log.warning("%s: resubmitted %s for %s", ref, jobs_submitted, plan)


def run_once(
    cfg: config_lib.Config,
    store: store_lib.Store,
    *,
    now: datetime.datetime | None = None,
    log: logging.Logger = logging.getLogger(__name__),
) -> int:
    """Runs one pass. Returns the process exit code.

    Changes nothing when Slurm or the queue can't be read.
    """
    now = now or queue.now_utc()
    lease = queue.Lease.acquire(store, cfg.queue_bucket, _owner(), cfg.lease_ttl_s, now)
    if lease is None:
        log.info("Another poller pass holds the lease")
        return 1
    try:
        try:
            jobs = slurm.live_jobs()
            requests = queue.list_requests(store, cfg.queue_bucket)
            image_ready = _image_ready(cfg, jobs, log)
        except Exception as e:
            log.error("Can't read Slurm or the queue, changing nothing: %s", e)
            return 1

        by_area: dict[str, list[queue.RequestState]] = collections.defaultdict(list)
        for state in requests.values():
            by_area[state.ref.area].append(state)
        newest = {
            area: max(states, key=lambda s: s.ref.request_id)
            for area, states in by_area.items()
        }
        active = sum(1 for s in newest.values() if s.active)

        summary: dict[str, list[str]] = {"active": [], "queued": [], "errors": []}
        for area in sorted(by_area):
            top = newest[area]
            try:
                for state in by_area[area]:
                    if state is top:
                        continue
                    if not state.final:
                        queue.finalize(
                            store,
                            cfg.queue_bucket,
                            state.ref,
                            queue.SUPERSEDED,
                            by="poller",
                            reason=f"Newer request {top.ref.request_id}",
                        )
                        log.info("%s: superseded", state.ref)
                    _stop_ended(cfg, store, state.ref, jobs)
                if top.final:
                    _stop_ended(cfg, store, top.ref, jobs)
                elif top.queued:
                    if active >= cfg.max_active or not image_ready:
                        summary["queued"].append(str(top.ref))
                    elif _start(cfg, store, top.ref, log):
                        active += 1
                        summary["active"].append(str(top.ref))
                else:
                    if image_ready:
                        _follow_up(cfg, store, top.ref, jobs, log)
                    summary["active"].append(str(top.ref))
            except Exception as e:
                log.exception("%s: %s", top.ref, e)
                summary["errors"].append(f"{top.ref}: {e}")

        store.write(
            cfg.queue_bucket,
            queue.HEARTBEAT,
            queue.to_json(
                {
                    "at": queue.now_utc().isoformat(),
                    "by": _owner(),
                    "poller_sha": _git_sha(cfg.code_dir),
                    "image_ready": image_ready,
                    **summary,
                }
            ),
        )
        return 2 if summary["errors"] else 0
    finally:
        lease.release()
