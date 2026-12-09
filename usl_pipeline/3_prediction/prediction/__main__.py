"""Stage 3 runner.

On the Torch host (google-cloud-storage only):
    poll | status [AREA] | cancel AREA | publish-model MODEL_ID SRC_DIR
    dry-run MANIFEST
In the image, started by the sbatch scripts:
    prep RUN_DIR | predict RUN_DIR [--scenario N] | publish RUN_DIR
Anywhere with the image's packages, writing nothing to GCS:
    run-local MANIFEST --model-dir DIR --work DIR [--chunks ...] [--scenarios ...]
"""

import argparse
import dataclasses
import datetime
import getpass
import logging
import os
import pathlib
import shutil
import sys
from typing import Sequence

from usl_lib.prediction import manifest
from prediction.orchestrator import config as config_lib
from prediction.orchestrator import queue
from prediction.orchestrator import rundir
from prediction.orchestrator import store as store_lib

log = logging.getLogger("prediction")


def _store(args: argparse.Namespace) -> store_lib.Store:
    if getattr(args, "local_store", None):
        return store_lib.LocalStore(args.local_store)
    return store_lib.GcsStore()


def _queue_bucket(args: argparse.Namespace) -> str:
    bucket = args.queue_bucket or os.environ.get("CIQ_QUEUE_BUCKET")
    if not bucket:
        raise config_lib.ConfigError("Pass --queue-bucket or set CIQ_QUEUE_BUCKET")
    return bucket


def cmd_poll(args: argparse.Namespace) -> int:
    from prediction.orchestrator import poller

    return poller.run_once(config_lib.Config.from_env(), _store(args))


def cmd_status(args: argparse.Namespace) -> int:
    store = _store(args)
    qb = _queue_bucket(args)
    try:
        beat = queue.read_json(store, qb, queue.HEARTBEAT)
        age = queue.now_utc() - datetime.datetime.fromisoformat(beat["at"])
        print(f"Poller last ran {int(age.total_seconds() // 60)} min ago: {beat}")
    except store_lib.ObjectNotFound:
        print("The poller has never run")
    for ref, state in sorted(queue.list_requests(store, qb, args.area).items()):
        if state.final:
            final = queue.read_final(store, qb, ref) or {}
            line = f"{final.get('state')} {final.get('reason', '')}".strip()
        elif state.claim:
            claim = queue.read_json(store, qb, ref.object(manifest.CLAIM))
            line = f"active since {claim['at']} in {claim['run_dir']}"
        else:
            line = "queued"
        print(f"{ref}: {line}")
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    store = _store(args)
    qb = _queue_bucket(args)
    open_requests = [
        ref
        for ref, state in queue.list_requests(store, qb, args.area).items()
        if not state.final
        and (args.request_id is None or ref.request_id == args.request_id)
    ]
    if not open_requests:
        print(f"No open request for {args.area}", file=sys.stderr)
        return 1
    for ref in open_requests:
        queue.finalize(
            store,
            qb,
            ref,
            queue.CANCELLED,
            by=f"cli:{getpass.getuser()}",
            reason=args.reason,
        )
        print(f"{ref}: cancelled; the poller stops its jobs on its next pass")
    return 0


def cmd_publish_model(args: argparse.Namespace) -> int:
    try:
        doc = queue.publish_model(
            _store(args),
            args.bucket,
            args.model_id,
            args.src_dir,
            source=args.source,
            created_by=f"cli:{getpass.getuser()}",
        )
    except ValueError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"Published gs://{args.bucket}/{args.model_id}/ ({len(doc['files'])} files)")
    return 0


def cmd_dry_run(args: argparse.Namespace) -> int:
    from prediction.orchestrator import poller

    cfg = config_lib.Config.from_env()
    try:
        run = poller.start_dry_run(cfg, args.manifest.read_text())
    except manifest.ManifestError as e:
        print(e, file=sys.stderr)
        return 1
    state = run.load_state()
    print(f"Submitted {state['attempts'][-1]['jobs']}")
    print(f"Mosaics will be in {run.mosaic_dir}; logs in {run.logs_dir}")
    return 0


def cmd_prep(args: argparse.Namespace) -> int:
    from prediction.jobs import prep

    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    return prep.run(rundir.RunDir(args.run_dir), _store(args), workers=workers)


def cmd_predict(args: argparse.Namespace) -> int:
    from prediction.jobs import predict

    scenario = args.scenario or int(os.environ["SLURM_ARRAY_TASK_ID"])
    return predict.run(
        rundir.RunDir(args.run_dir), scenario, batch_size=args.batch_size
    )


def cmd_publish(args: argparse.Namespace) -> int:
    from prediction.jobs import publish

    return publish.run(rundir.RunDir(args.run_dir), _store(args))


def cmd_run_local(args: argparse.Namespace) -> int:
    from prediction.jobs import predict
    from prediction.jobs import prep
    from prediction.jobs import publish

    m = manifest.Manifest.from_json(args.manifest.read_text())
    if args.chunks:
        keep = set(args.chunks.split(","))
        chunks = tuple(c for c in m.chunks if c.name in keep)
        if len(chunks) != len(keep):
            print(f"Unknown chunks: {keep - {c.name for c in chunks}}", file=sys.stderr)
            return 1
        m = dataclasses.replace(m, chunks=chunks)
    run_dir = rundir.RunDir(args.work)
    run_dir.ensure(m.to_json(), {"queue_bucket": None, "model_id": None})
    if not run_dir.model_dir.exists():
        shutil.copytree(args.model_dir, run_dir.model_dir)

    store = _store(args)
    code = prep.run(run_dir, store, workers=args.workers)
    if code:
        return code
    scenarios = (
        [int(s) for s in args.scenarios.split(",")]
        if args.scenarios
        else list(range(1, manifest.SCENARIO_COUNT + 1))
    )
    for i in scenarios:
        code = predict.run(run_dir, i, batch_size=args.batch_size)
        if code:
            return code
    publish.build_mosaics(run_dir, scenarios)
    print(f"Chunk TIFs in {run_dir.path / 'out'}; mosaics in {run_dir.mosaic_dir}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m prediction",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--local-store",
        type=pathlib.Path,
        help="Use a local directory instead of GCS (tests).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("poll", help="One poller pass (cron)").set_defaults(fn=cmd_poll)

    p = sub.add_parser("status", help="Requests and the poller heartbeat")
    p.add_argument("area", nargs="?")
    p.add_argument("--queue-bucket")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("cancel", help="Cancel an area's open requests")
    p.add_argument("area")
    p.add_argument("--request-id")
    p.add_argument("--reason", default="Cancelled by hand")
    p.add_argument("--queue-bucket")
    p.set_defaults(fn=cmd_cancel)

    p = sub.add_parser("publish-model", help="Upload a SavedModel, create-only")
    p.add_argument("model_id", help="YYYYMMDD-<name>-<0..100>")
    p.add_argument("src_dir", type=pathlib.Path)
    p.add_argument("--bucket", default="test-climateiq-flood-models")
    p.add_argument("--source", required=True, help="Where the model came from")
    p.set_defaults(fn=cmd_publish_model)

    p = sub.add_parser(
        "dry-run", help="Run a manifest's job chain without the queue or uploads"
    )
    p.add_argument("manifest", type=pathlib.Path)
    p.set_defaults(fn=cmd_dry_run)

    p = sub.add_parser("prep", help="Fetch inputs and build model inputs")
    p.add_argument("run_dir", type=pathlib.Path)
    p.add_argument("--workers", type=int)
    p.set_defaults(fn=cmd_prep)

    p = sub.add_parser("predict", help="Predict one scenario")
    p.add_argument("run_dir", type=pathlib.Path)
    p.add_argument("--scenario", type=int, help="Defaults to SLURM_ARRAY_TASK_ID")
    p.add_argument("--batch-size", type=int, default=50)
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("publish", help="Mosaic, upload and end the request")
    p.add_argument("run_dir", type=pathlib.Path)
    p.set_defaults(fn=cmd_publish)

    p = sub.add_parser("run-local", help="Predict without the queue or uploads")
    p.add_argument("manifest", type=pathlib.Path)
    p.add_argument("--model-dir", type=pathlib.Path, required=True)
    p.add_argument("--work", type=pathlib.Path, required=True)
    p.add_argument("--chunks", help="Comma-separated chunk names")
    p.add_argument("--scenarios", help="Comma-separated scenario numbers")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=50)
    p.set_defaults(fn=cmd_run_local)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Runs a subcommand and returns its exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _parser().parse_args(argv)
    try:
        return args.fn(args)
    except config_lib.ConfigError as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
