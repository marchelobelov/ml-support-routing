from stat import S_IRGRP, S_IROTH, S_IRUSR

import pytest
from fastapi.testclient import TestClient

import pipeline
from app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "STATE", tmp_path)
    work = tmp_path / "work"
    pipeline.prepare(work, "complaint")
    pipeline.evaluate(work)
    version = pipeline.publish(work)
    pipeline.activate(version)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "releases/current"))
    with TestClient(app) as service:
        yield service, version


def test_health_and_version(client):
    service, version = client
    assert service.get("/health").json() == {"status": "ok"}
    assert service.get("/version").json()["version"] == version


@pytest.mark.parametrize("text", [
    "При оплате с карты произошло двойное списание",
    "Курьер доставил вчера заказ, но я увидел что деньги списались дважды!",
])
def test_prediction(client, text):
    service, version = client
    response = service.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert response.json() == {
        "category": "payment", "version": version, "request_id": response.headers["X-Request-ID"]
    }


@pytest.mark.parametrize("value", ["  ", 123, "a" * 501])
def test_bad_input(client, monkeypatch, value):
    service, version = client

    def unexpected_call(*args):
        pytest.fail("Invalid input reached the model")

    monkeypatch.setattr(app.state.model, "predict", unexpected_call)
    response = service.post("/predict", json={"text": value})
    assert response.status_code == 422
    assert response.json()["version"] == version


def test_quality_gate_blocks_publication(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "STATE", tmp_path)
    work = tmp_path / "work"
    pipeline.prepare(work, "rejected")
    pipeline.evaluate(work)
    with pytest.raises(ValueError, match="Quality gate rejected"):
        pipeline.publish(work)
    assert not (tmp_path / "releases").exists()


def test_release_manifest_readable_by_container(client, tmp_path):
    _, version = client
    manifest = tmp_path / "releases" / version / "manifest.json"
    read_bits = S_IRUSR | S_IRGRP | S_IROTH
    assert manifest.stat().st_mode & read_bits == read_bits
