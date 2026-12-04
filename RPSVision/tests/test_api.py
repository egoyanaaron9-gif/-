from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import app.main as api_module
from app.main import create_app

TEST_USER = "test-user"
TEST_PASSWORD = "test-password"


class FakeModel:
    def __init__(self, result=None, fail=False):
        self.result = result if result is not None else np.array([[0.1, 0.8, 0.1]], dtype=np.float32)
        self.fail = fail

    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 128, 128, 3)
        assert batch.dtype == np.float32
        if self.fail:
            raise RuntimeError("test model failure")
        return self.result


def make_png():
    image = Image.new("RGB", (40, 40), color=(120, 80, 30))
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def client_for(monkeypatch, model=None, load_error=False, max_size_mb=5):
    monkeypatch.setenv("API_USER", TEST_USER)
    monkeypatch.setenv("API_PASSWORD", TEST_PASSWORD)
    monkeypatch.setenv("MAX_FILE_SIZE_MB", str(max_size_mb))

    def fake_loader(settings):
        if load_error:
            raise FileNotFoundError("test missing model")
        return model or FakeModel(), ["paper", "rock", "scissors"]

    monkeypatch.setattr(api_module, "load_model_bundle", fake_loader)
    app = create_app()
    return TestClient(app)


def test_info_endpoint(monkeypatch):
    with client_for(monkeypatch) as client:
        response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["classes"] == ["paper", "rock", "scissors"]
    assert body["input_size"] == [128, 128, 3]
    assert body["model_loaded"] is True


def test_predict_requires_basic_auth(monkeypatch):
    with client_for(monkeypatch) as client:
        response = client.post("/predict", files={"file": ("sample.png", make_png(), "image/png")})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_predict_success(monkeypatch):
    with client_for(monkeypatch) as client:
        response = client.post(
            "/predict?top_k=2",
            files={"file": ("sample.png", make_png(), "image/png")},
            auth=(TEST_USER, TEST_PASSWORD),
        )
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] == "rock"
    assert len(body["top_k"]) == 2
    assert body["top_k"][0]["class"] == "rock"


def test_predict_rejects_corrupted_image(monkeypatch):
    with client_for(monkeypatch) as client:
        response = client.post(
            "/predict",
            files={"file": ("broken.png", b"not an image", "image/png")},
            auth=(TEST_USER, TEST_PASSWORD),
        )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_IMAGE"


def test_predict_rejects_empty_image(monkeypatch):
    with client_for(monkeypatch) as client:
        response = client.post(
            "/predict",
            files={"file": ("empty.png", b"", "image/png")},
            auth=(TEST_USER, TEST_PASSWORD),
        )
    assert response.status_code == 400


def test_predict_rejects_large_file(monkeypatch):
    with client_for(monkeypatch, max_size_mb=0.0001) as client:
        response = client.post(
            "/predict",
            files={"file": ("large.png", make_png() * 100, "image/png")},
            auth=(TEST_USER, TEST_PASSWORD),
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "FILE_TOO_LARGE"


def test_predict_validates_top_k(monkeypatch):
    with client_for(monkeypatch) as client:
        response = client.post(
            "/predict?top_k=4",
            files={"file": ("sample.png", make_png(), "image/png")},
            auth=(TEST_USER, TEST_PASSWORD),
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_PARAMETERS"


def test_predict_returns_503_when_model_not_loaded(monkeypatch):
    with client_for(monkeypatch, load_error=True) as client:
        response = client.post(
            "/predict",
            files={"file": ("sample.png", make_png(), "image/png")},
            auth=(TEST_USER, TEST_PASSWORD),
        )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "MODEL_NOT_READY"


def test_batch_prediction(monkeypatch):
    with client_for(monkeypatch) as client:
        response = client.post(
            "/predict/batch?top_k=1",
            files=[
                ("files", ("one.png", make_png(), "image/png")),
                ("files", ("two.png", make_png(), "image/png")),
            ],
            auth=(TEST_USER, TEST_PASSWORD),
        )
    assert response.status_code == 200
    assert response.json()["count"] == 2
    assert len(response.json()["predictions"]) == 2


def test_internal_error_has_no_traceback(monkeypatch):
    with client_for(monkeypatch, model=FakeModel(fail=True)) as client:
        response = client.post(
            "/predict",
            files={"file": ("sample.png", make_png(), "image/png")},
            auth=(TEST_USER, TEST_PASSWORD),
        )
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "INTERNAL_ERROR"
    assert "Traceback" not in response.text


def test_health_reports_model_not_ready(monkeypatch):
    with client_for(monkeypatch, load_error=True) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False
