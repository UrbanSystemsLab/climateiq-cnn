import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

BLOCK = """
import importlib
import pkgutil
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"numpy", "scipy", "rasterio", "tensorflow",
                                  "whitebox", "google"}:
            raise ImportError(f"host must not import {name}")

sys.meta_path.insert(0, Block())
import prediction.__main__
import prediction.orchestrator

names = sorted(m.name for m in pkgutil.iter_modules(prediction.orchestrator.__path__))
assert "poller" in names, names
for name in names:
    importlib.import_module(f"prediction.orchestrator.{name}")
prediction.__main__._parser().parse_args(["poll"])
print("ok")
"""


def test_orchestrator_needs_only_the_standard_library():
    env_path = f"{ROOT}:{ROOT.parent / 'usl_lib'}"
    result = subprocess.run(
        [sys.executable, "-c", BLOCK],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": env_path},
        cwd=ROOT,
    )
    assert result.stdout.strip() == "ok", result.stderr
