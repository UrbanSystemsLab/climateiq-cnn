import datetime

import pytest

from usl_lib.prediction import manifest
from prediction.orchestrator import queue
from prediction.orchestrator import store as store_lib

import conftest


def test_local_store_create_only_and_generations(store, tmp_path):
    assert store.create("b", "a/x.json", b"1")
    assert not store.create("b", "a/x.json", b"2")
    assert store.read("b", "a/x.json") == b"1"
    info = store.stat("b", "a/x.json")
    f = tmp_path / "f"
    f.write_bytes(b"new")
    with pytest.raises(store_lib.Conflict):
        store.upload(f, "b", "a/x.json", if_generation_match=0)
    with pytest.raises(store_lib.Conflict):
        store.upload(f, "b", "a/x.json", if_generation_match=info.generation + 1)
    store.upload(
        f, "b", "a/x.json", metadata={"k": "v"}, if_generation_match=info.generation
    )
    assert store.stat("b", "a/x.json").metadata == {"k": "v"}
    assert not store.delete("b", "a/x.json", generation=info.generation)
    assert [i.name for i in store.list("b", "a/")] == ["a/x.json"]
    assert store.delete("b", "a/x.json")
    assert store.stat("b", "a/x.json") is None
    with pytest.raises(store_lib.ObjectNotFound):
        store.read("b", "a/x.json")


def test_local_store_download_checks_crc(store, tmp_path):
    store.write("b", "x", b"data")
    crc = store.stat("b", "x").crc32c
    store.download("b", "x", tmp_path / "out", crc32c=crc)
    assert (tmp_path / "out").read_bytes() == b"data"
    with pytest.raises(store_lib.InputChanged):
        store.download("b", "x", tmp_path / "out2", crc32c="0")
    assert not (tmp_path / "out2").exists()


def test_gcs_store_needs_no_project(monkeypatch, tmp_path):
    adc = tmp_path / "application_default_credentials.json"
    adc.write_text(
        '{"type": "authorized_user", "client_id": "c", "client_secret": "s",'
        ' "refresh_token": "r"}'
    )
    for var in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT", "CLOUDSDK_CORE_PROJECT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc))
    monkeypatch.setenv("PATH", str(tmp_path))
    assert store_lib.GcsStore()._client.project is None


def test_from_spec(store):
    assert store_lib.from_spec(store.spec()).root == store.root


def test_request_states(store):
    a = queue.RequestRef("A_B_C", "20261201T000000Z-manual")
    b = queue.RequestRef("A_B_C", "20261202T000000Z-manual")
    for ref in (a, b):
        store.create(conftest.QUEUE, ref.object(manifest.MANIFEST), b"{}")
    store.create(conftest.QUEUE, "requests/X_Y_Z/r/claim.json", b"{}")
    assert queue.claim(store, conftest.QUEUE, a, {})
    assert not queue.claim(store, conftest.QUEUE, a, {})
    assert queue.finalize(store, conftest.QUEUE, a, queue.FAILED, by="t", reason="r")
    assert not queue.finalize(store, conftest.QUEUE, a, queue.PUBLISHED, by="t")
    assert queue.read_final(store, conftest.QUEUE, a)["state"] == queue.FAILED

    states = queue.list_requests(store, conftest.QUEUE)
    assert set(states) == {a, b}
    assert states[a].final and not states[a].active
    assert states[b].queued
    assert queue.newer_request_exists(store, conftest.QUEUE, a)
    assert not queue.newer_request_exists(store, conftest.QUEUE, b)
    with pytest.raises(ValueError):
        queue.finalize(store, conftest.QUEUE, b, "done", by="t")


def test_job_base_differs_by_bucket_and_request():
    ref = queue.RequestRef("USA_CA_Watsonville", "20261201T000000Z-manual")
    other = queue.RequestRef("USA_CA_Watsonville", "20261202T000000Z-manual")
    base = queue.job_base("test-climateiq-prediction-jobs", ref)
    assert base.startswith("ciq-USA_CA_Watsonville-")
    assert base != queue.job_base("climateiq-prediction-jobs", ref)
    assert base != queue.job_base("test-climateiq-prediction-jobs", other)


def test_lease(store):
    now = queue.now_utc()
    lease = queue.Lease.acquire(store, "q", "a", 60, now)
    assert lease is not None
    assert queue.Lease.acquire(store, "q", "b", 60, now) is None
    later = now + datetime.timedelta(seconds=120)
    stale = queue.Lease.acquire(store, "q", "b", 60, later)
    assert stale is not None
    lease.release()
    assert store.stat("q", queue.LEASE) is not None
    stale.release()
    assert store.stat("q", queue.LEASE) is None


@pytest.mark.parametrize(
    "model_id,ok",
    [
        ("20261119-physics-convlstm-p256-1", True),
        ("20261119-m-0", True),
        ("20261119-m-100", True),
        ("20261119-m-101", False),
        ("20261119-m-01", False),
        ("20261119-Model-1", False),
        ("20261340-m-1", False),
        ("2026111-m-1", False),
        ("20261119-m", False),
    ],
)
def test_check_model_id(model_id, ok):
    if ok:
        queue.check_model_id(model_id)
    else:
        with pytest.raises(ValueError):
            queue.check_model_id(model_id)


def test_publish_and_fetch_model(store, tmp_path):
    conftest.publish_fake_model(store, tmp_path)
    doc = queue.read_json(store, conftest.MODELS, f"{conftest.MODEL_ID}/model.json")
    assert set(doc["files"]) == {"saved_model.pb", "variables/variables.index"}
    assert doc["tf_git_version"] == "v2.15.0-rc1-8-g6887368d6d4"
    with pytest.raises(ValueError, match="already exists"):
        conftest.publish_fake_model(store, tmp_path / "again")

    dest = tmp_path / "model"
    queue.fetch_model(store, conftest.MODELS, conftest.MODEL_ID, dest)
    assert (dest / "variables" / "variables.index").read_bytes() == b"index"

    store.write(
        conftest.MODELS,
        f"{conftest.MODEL_ID}/savedmodel/variables/variables.index",
        b"x",
    )
    with pytest.raises(store_lib.InputChanged):
        queue.fetch_model(store, conftest.MODELS, conftest.MODEL_ID, tmp_path / "m2")
