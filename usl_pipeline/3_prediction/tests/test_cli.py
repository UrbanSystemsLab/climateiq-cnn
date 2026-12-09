import subprocess

import rasterio

from prediction import __main__ as cli
from prediction.jobs import predict
from prediction.orchestrator import queue

import conftest


def _cli(store, *args) -> int:
    return cli.main(["--local-store", str(store.root), *args])


def test_status_and_cancel(city, capsys):
    ref = city.enqueue()
    q = ["--queue-bucket", conftest.QUEUE]
    assert _cli(city.store, "status", *q) == 0
    assert f"{ref}: queued" in capsys.readouterr().out
    assert _cli(city.store, "cancel", conftest.AREA, *q) == 0
    assert queue.read_final(city.store, conftest.QUEUE, ref)["state"] == "cancelled"
    assert _cli(city.store, "cancel", conftest.AREA, *q) == 1
    assert _cli(city.store, "status", *q) == 0
    assert f"{ref}: cancelled Cancelled by hand" in capsys.readouterr().out


def test_status_needs_a_queue_bucket(store, monkeypatch):
    monkeypatch.delenv("CIQ_QUEUE_BUCKET", raising=False)
    assert _cli(store, "status") == 2


def test_publish_model(store, tmp_path):
    (tmp_path / "saved_model.pb").write_bytes(b"x")

    def publish(model_id):
        args = ["--bucket", conftest.MODELS, "--source", "test"]
        return _cli(store, "publish-model", model_id, str(tmp_path), *args)

    assert publish("20261119-Physics-1") == 1
    assert publish("20261119-physics-convlstm-p256-1") == 0
    assert publish("20261119-physics-convlstm-p256-1") == 1
    assert store.stat(conftest.MODELS, "20261119-physics-convlstm-p256-1/model.json")


def test_run_local(city, tmp_path, monkeypatch, no_whitebox):
    path = tmp_path / "manifest.json"
    path.write_text(city.manifest.to_json())
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "saved_model.pb").write_bytes(b"x")
    monkeypatch.setattr(predict, "TfModel", lambda p: conftest.FakeModel())
    work = tmp_path / "work"
    args = ["run-local", str(path), "--model-dir", str(model_dir), "--work", str(work)]
    assert _cli(city.store, *args, "--chunks", "chunk_0_0", "--scenarios", "2") == 0
    assert [p.name for p in (work / "out" / "2").glob("*.tif")] == ["chunk_0_0.tif"]
    with rasterio.open(work / "mosaic" / "2.tif") as src:
        assert src.crs.to_string() == "EPSG:4326"
    assert not (work / "mosaic" / "1.tif").exists()
    assert _cli(city.store, *args, "--chunks", "chunk_9_9") == 1


def test_shell_scripts_parse():
    for path in (conftest.REPO / "usl_pipeline/3_prediction/slurm").iterdir():
        subprocess.run(["bash", "-n", str(path)], check=True)
