"""Runner settings, read from `CIQ_*` environment variables (see torch.env.example)."""

import dataclasses
import os
import pathlib
from typing import Mapping

IMAGE_URI = (
    "us-central1-docker.pkg.dev/climateiq-test/usl-pipeline/prediction"
    "@sha256:4c6d4ed37c28ce47f58e26d5df4a7e9523f219e08d40c221f1c213be687818a2"
)


class ConfigError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class Config:
    queue_bucket: str
    models_bucket: str
    model_id: str
    root: pathlib.Path
    code_dir: pathlib.Path
    image: str
    account: str
    gpu_constraint: str = "rtx6000|l40s|a100|h100|h200"
    max_active: int = 2
    max_attempts: int = 3
    lease_ttl_s: int = 1800

    @property
    def slurm_dir(self) -> pathlib.Path:
        """Directory holding the sbatch scripts."""
        return self.code_dir / "usl_pipeline" / "3_prediction" / "slurm"

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Config":
        """Reads the settings.

        Raises:
            ConfigError: A required variable is missing.
        """

        def need(name: str) -> str:
            value = env.get(name)
            if not value:
                raise ConfigError(f"{name} is not set")
            return value

        root = pathlib.Path(need("CIQ_ROOT"))
        digest = IMAGE_URI.rsplit(":", 1)[1]
        return cls(
            queue_bucket=need("CIQ_QUEUE_BUCKET"),
            models_bucket=env.get("CIQ_MODELS_BUCKET", "test-climateiq-flood-models"),
            model_id=need("CIQ_MODEL_ID"),
            root=root,
            code_dir=pathlib.Path(need("CIQ_CODE_DIR")),
            image=str(root / "images" / f"prediction-{digest[:16]}.sif"),
            account=need("CIQ_ACCOUNT"),
            gpu_constraint=env.get("CIQ_GPU_CONSTRAINT", cls.gpu_constraint),
            max_active=int(env.get("CIQ_MAX_ACTIVE", cls.max_active)),
            max_attempts=int(env.get("CIQ_MAX_ATTEMPTS", cls.max_attempts)),
            lease_ttl_s=int(env.get("CIQ_LEASE_TTL_S", cls.lease_ttl_s)),
        )
