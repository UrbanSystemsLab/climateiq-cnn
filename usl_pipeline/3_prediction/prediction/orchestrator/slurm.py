"""Thin wrappers over squeue, sbatch and scancel."""

import dataclasses
import pathlib
import subprocess
from typing import Sequence

TIMEOUT_S = 60


class SlurmError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Job:
    job_id: str
    name: str
    state: str
    reason: str


def _run(args: Sequence[str]) -> str:
    try:
        result = subprocess.run(
            list(args), capture_output=True, text=True, timeout=TIMEOUT_S
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SlurmError(f"{args[0]}: {e}") from e
    if result.returncode != 0:
        raise SlurmError(
            f"{' '.join(args)} exited {result.returncode}: {result.stderr.strip()}"
        )
    return result.stdout


def live_jobs(prefix: str = "ciq-") -> list[Job]:
    """The user's pending and running jobs whose names start with `prefix`.

    Raises:
        SlurmError: squeue failed.
    """
    out = _run(["squeue", "--me", "--noheader", "--format=%i|%j|%T|%r"])
    jobs = []
    for line in out.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 4 and parts[1].startswith(prefix):
            jobs.append(Job(*parts))
    return jobs


def submit(
    script: pathlib.Path,
    args: Sequence[str],
    *,
    name: str,
    account: str,
    output: str,
    array: str | None = None,
    after_ok: str | None = None,
    constraint: str | None = None,
) -> str:
    """Submits a batch job and returns its id."""
    cmd = [
        "sbatch",
        "--parsable",
        f"--account={account}",
        f"--job-name={name}",
        f"--output={output}",
    ]
    if array:
        cmd.append(f"--array={array}")
    if after_ok:
        cmd += [f"--dependency=afterok:{after_ok}", "--kill-on-invalid-dep=yes"]
    if constraint:
        cmd.append(f"--constraint={constraint}")
    cmd += [str(script), *args]
    job_id = _run(cmd).strip().split(";")[0]
    if not job_id:
        raise SlurmError(f"sbatch printed no job id for {name}")
    return job_id


def cancel(job_ids: Sequence[str]) -> None:
    """Cancels jobs."""
    if job_ids:
        _run(["scancel", *job_ids])
