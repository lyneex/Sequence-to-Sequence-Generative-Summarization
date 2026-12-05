"""End-to-end API tests (mock backend, temporary artefacts)."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health(client: TestClient):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_backend"] == "mock"
    assert payload["training_api_enabled"] is True


def test_models_and_languages(client: TestClient):
    models = client.get("/api/v1/models")
    assert models.status_code == 200
    assert len(models.json()) >= 5
    languages = client.get("/api/v1/languages")
    assert languages.status_code == 200
    codes = {item["code"] for item in languages.json()}
    assert {"hi", "bn", "ta", "te", "en"} <= codes


def test_meta(client: TestClient):
    response = client.get("/api/v1/meta")
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["objectives"]) == 4
    assert "ROUGE-1" in payload["metrics"]


def test_summarize(client: TestClient, hindi_source):
    response = client.post(
        "/api/v1/summarize",
        json={
            "text": hindi_source,
            "language": "hi",
            "reference": "चंद्रयान-3 की लैंडिंग की तैयारी पूरी",
            "return_attention": True,
            "decoding": {"num_beams": 4, "length_penalty": 1.0, "max_length": 40},
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["summary"]
    assert payload["model"]["id"] == "mock"
    assert payload["metrics"]["rouge1"]["fmeasure"] >= 0
    assert payload["faithfulness"]["score"] >= 0
    assert payload["attention"]["method"] == "lexical-salience"
    assert payload["stats"]["decoding"]["num_beams"] == 4


def test_summarize_validation_error(client: TestClient):
    response = client.post("/api/v1/summarize", json={"text": "   ", "language": "hi"})
    assert response.status_code == 422


def test_batch_summarize(client: TestClient, hindi_source):
    response = client.post(
        "/api/v1/summarize/batch",
        json={"items": [{"text": hindi_source, "language": "hi"}, {"text": hindi_source, "language": "hi"}]},
    )
    assert response.status_code == 200
    assert response.json()["count"] == 2


def test_compare(client: TestClient, hindi_source):
    response = client.post(
        "/api/v1/summarize/compare",
        json={"text": hindi_source, "language": "hi", "return_faithfulness": False},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["extractive"]["model"]["id"] == "extractive"
    assert payload["abstractive"]["model"]["id"] == "mock"


def test_evaluate_pairs(client: TestClient):
    response = client.post(
        "/api/v1/evaluate",
        json={
            "language": "en",
            "pairs": [
                {
                    "source": "ISRO said the mission is on schedule for a landing next week.",
                    "reference": "ISRO says the mission is on schedule.",
                    "hypothesis": "ISRO says the mission is on schedule.",
                }
            ],
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["aggregate"]["count"] == 1
    assert payload["aggregate"]["rouge1"] == 1.0
    assert payload["report_path"]


def test_evaluate_dataset_and_reports(client: TestClient):
    response = client.post(
        "/api/v1/evaluate/dataset",
        json={
            "dataset": "indic_sample",
            "language": "hi",
            "split": "test",
            "limit": 3,
            "model": "mock",
            "bertscore": True,
            "faithfulness": True,
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["aggregate"]["count"] == 3
    assert payload["examples"][0]["hypothesis"]

    latest = client.get("/api/v1/evaluations/latest")
    assert latest.status_code == 200
    report_id = latest.json()["id"]

    markdown = client.get(f"/api/v1/evaluations/{report_id}/markdown")
    assert markdown.status_code == 200
    assert "ROUGE-1" in markdown.text


def test_datasets_endpoints(client: TestClient):
    listing = client.get("/api/v1/datasets")
    assert listing.status_code == 200
    ids = {item["id"] for item in listing.json()}
    assert "indic_sample" in ids

    preview = client.get("/api/v1/datasets/indic_sample/preview?language=hi&limit=2")
    assert preview.status_code == 200
    assert len(preview.json()["rows"]) == 2

    missing = client.get("/api/v1/datasets/nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "dataset_not_found"


def test_experiments_endpoint(client: TestClient):
    latest = client.get("/api/v1/experiments/vocab-sharing")
    assert latest.status_code == 200
    assert "analysis" in latest.json()
    analysis = client.post(
        "/api/v1/experiments/vocab-sharing/analyze",
        json={"languages": ["hi", "en"]},
    )
    assert analysis.status_code == 200
    assert analysis.json()["status"] in {"unavailable", "partial", "completed"}


def test_training_status_and_guard(client: TestClient, monkeypatch):
    status = client.get("/api/v1/training/status")
    assert status.status_code == 200
    assert status.json()["enabled"] is True

    # Force the "ML stack missing" branch so the test is independent of whether
    # torch/transformers happen to be installed on the machine running the suite.
    monkeypatch.setattr(
        "backend.app.api.routes.training.hf_stack_available", lambda: False
    )
    response = client.post("/api/v1/training/jobs", json={"language": "hi"})
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "feature_disabled"


def test_root_serves_frontend_or_metadata(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "") or "application/json" in response.headers.get("content-type", "")
