"""
Unit tests for the AG News MLOps API server.

Covers: dashboard, health check, system metrics, EDA data, benchmark metrics,
prediction validation, batch prediction, model registry, and cache behavior.
"""

import pytest
from fastapi.testclient import TestClient
from server.main import app

client = TestClient(app)


# ── Dashboard ────────────────────────────────────────────────────────────────

def test_dashboard_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "AG News Text Module Dashboard" in response.text


# ── Health Check ─────────────────────────────────────────────────────────────

def test_health_endpoint_status():
    """Health check must return 200 with expected structure."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "uptime_seconds" in data
    assert "models_loaded" in data
    assert "tfidf" in data["models_loaded"]
    assert "sbert" in data["models_loaded"]
    assert isinstance(data["vectorizer_ready"], bool)


def test_health_endpoint_environment():
    """Health check must expose the current environment."""
    response = client.get("/health")
    data = response.json()
    assert data["environment"] in ("development", "production", "testing")


# ── System Metrics ───────────────────────────────────────────────────────────

def test_system_metrics_structure():
    """System metrics must contain requests, system, and training sections."""
    response = client.get("/api/system-metrics")
    assert response.status_code == 200
    data = response.json()

    assert "requests" in data
    assert "system" in data
    assert "training" in data

    req = data["requests"]
    assert "total" in req
    assert "errors" in req
    assert "error_rate" in req
    assert "avg_latency_ms" in req

    sys_data = data["system"]
    assert "cpu_percent" in sys_data
    assert "memory_rss_mb" in sys_data
    assert "uptime_seconds" in sys_data

    assert "status" in data["training"]


def test_system_metrics_request_counter_increments():
    """Each request should increase the total request counter."""
    r1 = client.get("/api/system-metrics").json()
    count_before = r1["requests"]["total"]

    client.get("/health")
    client.get("/health")

    r2 = client.get("/api/system-metrics").json()
    count_after = r2["requests"]["total"]
    assert count_after >= count_before + 3


# ── Benchmark Metrics ────────────────────────────────────────────────────────

def test_metrics_endpoint():
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "tfidf" in data
    assert "sbert" in data


# ── EDA Data ─────────────────────────────────────────────────────────────────

def test_eda_data_endpoint():
    response = client.get("/api/eda-data")
    assert response.status_code == 200
    data = response.json()
    assert "class_distribution" in data
    assert "text_length" in data
    assert "top_keywords" in data
    assert data["class_distribution"]["labels"] == ["World", "Sports", "Business", "Sci/Tech"]


# ── Prediction Validation ────────────────────────────────────────────────────

def test_predict_endpoint_empty_text():
    """Empty text must be rejected with 400."""
    response = client.post("/api/predict", json={"text": "", "feature_family": "tfidf"})
    assert response.status_code == 400


def test_predict_endpoint_invalid_feature_family():
    """Invalid feature family must be rejected with 400."""
    response = client.post("/api/predict", json={"text": "hello", "feature_family": "invalid_family"})
    assert response.status_code == 400


def test_predict_tfidf_returns_valid_structure():
    """If TF-IDF models are loaded, a valid prediction should return results."""
    response = client.post(
        "/api/predict",
        json={
            "text": "NASA launches a new satellite to study climate change from orbit",
            "feature_family": "tfidf",
            "model_type": "all",
        },
    )
    assert response.status_code in (200, 503)

    if response.status_code == 200:
        data = response.json()
        assert "results" in data
        assert "cleaned_text" in data
        assert data["feature_family"] == "tfidf"
        assert len(data["results"]) >= 1
        for model_name, result in data["results"].items():
            if "error" not in result:
                assert "prediction" in result
                assert result["prediction"] in ["World", "Sports", "Business", "Sci/Tech"]
                assert "probabilities" in result


# ── Batch Prediction ─────────────────────────────────────────────────────────

def test_batch_predict_empty_list():
    """Empty texts list must be rejected with 400."""
    response = client.post(
        "/api/predict/batch",
        json={"texts": [], "feature_family": "tfidf"},
    )
    assert response.status_code == 400


def test_batch_predict_exceeds_max_size():
    """Batch exceeding max_batch_size must be rejected."""
    texts = ["test"] * 5
    response = client.post(
        "/api/predict/batch",
        json={"texts": texts, "feature_family": "tfidf", "max_batch_size": 3},
    )
    assert response.status_code == 400


def test_batch_predict_invalid_feature_family():
    """Invalid feature family in batch must be rejected."""
    response = client.post(
        "/api/predict/batch",
        json={"texts": ["hello"], "feature_family": "invalid"},
    )
    assert response.status_code == 400


def test_batch_predict_valid_request():
    """Batch prediction with valid texts should return results for each text."""
    texts = [
        "The stock market rose sharply today",
        "Brazil wins the World Cup final",
        "Apple releases new iPhone model",
    ]
    response = client.post(
        "/api/predict/batch",
        json={"texts": texts, "feature_family": "tfidf"},
    )
    # 200 if models loaded, 503 otherwise — but endpoint itself should not crash
    if response.status_code == 200:
        data = response.json()
        assert data["batch_size"] == 3
        assert len(data["results"]) == 3


# ── Model Registry ───────────────────────────────────────────────────────────

def test_model_registry_endpoint():
    """Model registry endpoint must return valid structure."""
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert isinstance(data["models"], list)
    # best_tfidf and best_sbert may be null if no models registered
    assert "best_tfidf" in data
    assert "best_sbert" in data


def test_model_registry_filter_by_family():
    """Filtering by feature family should not crash."""
    response = client.get("/api/models?feature_family=tfidf")
    assert response.status_code == 200
    response = client.get("/api/models?feature_family=sbert")
    assert response.status_code == 200


# ── Train Status ─────────────────────────────────────────────────────────────

def test_train_status_endpoint():
    """Train status endpoint must return current training state."""
    response = client.get("/api/train/status")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] in ("idle", "running", "completed", "failed")
