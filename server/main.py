"""
AG News MLOps System — FastAPI Application Server.

Production-grade real-time text classification API with:
- Structured logging (JSON / text)
- Request metrics middleware (latency, throughput, error rate)
- Health check and system metrics endpoints
- Prediction caching (LRU) and batch prediction
- Ensemble model support
- Model version registry
- Async model retraining trigger
"""

import functools
import hashlib
import logging
import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import joblib
import psutil

from fastapi import FastAPI, Request, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from contextlib import asynccontextmanager

# ── Project bootstrap ────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config import Config
from modules.text_preprocess import TextCleaner
from server.settings import settings
from server.logging_config import setup_logging
from server.model_registry import ModelRegistry

# Initialise structured logging before anything else
setup_logging()
logger = logging.getLogger("ag_news")

# ── Request Metrics (in-memory counters) ─────────────────────────────────────
_metrics = {
    "total_requests": 0,
    "total_errors": 0,
    "total_predictions": 0,
    "cache_hits": 0,
    "latency_sum": 0.0,          # cumulative seconds
    "startup_time": None,        # set at lifespan start
}

# ── Global Configuration ────────────────────────────────────────────────────
cfg = Config()

# ── Model Registry ───────────────────────────────────────────────────────────
model_registry = ModelRegistry(registry_path=cfg.model_dir / "registry.json")

# ── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    _metrics["startup_time"] = time.time()
    logger.info(
        "Application starting",
        extra={"env": settings.app_env, "host": settings.app_host, "port": settings.app_port},
    )
    load_models()
    logger.info("Lifespan startup complete — ready to serve requests")
    yield
    logger.info("Application shutting down")

# ── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="AG News MLOps System",
    description="Production-grade real-time text classification and monitoring API",
    version="2.0.0",
    lifespan=lifespan,
)


# Templates
templates_dir = PROJECT_ROOT / "server" / "templates"
templates_dir.mkdir(parents=True, exist_ok=True)
templates = Jinja2Templates(directory=str(templates_dir))

# ── Model Cache ──────────────────────────────────────────────────────────────
models_cache: Dict[str, Dict] = {"tfidf": {}, "sbert": {}, "ensemble": {}}
vectorizer_cache = None
sbert_model = None

# Training state
training_state = {
    "status": "idle",
    "error": None,
    "last_run": None,
    "log_output": "",
}

# ── Prediction Cache (LRU) ───────────────────────────────────────────────────
@functools.lru_cache(maxsize=1024)
def _cached_predict_single(text: str, feature_family: str, model_type: str) -> str:
    """Cache wrapper — returns JSON-serialized prediction result."""
    import json
    result = _predict_core(text, feature_family, model_type)
    _metrics["cache_hits"] += 1  # Will be counted on cache HIT (next call)
    return json.dumps(result, ensure_ascii=False)

# ── Pydantic Schemas ─────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    text: str
    feature_family: str = "tfidf"
    model_type: str = "all"

class BatchPredictRequest(BaseModel):
    texts: List[str]
    feature_family: str = "tfidf"
    model_type: str = "all"
    max_batch_size: int = 100

class TrainRequest(BaseModel):
    mode: str = "demo"

# ── Request Metrics Middleware ───────────────────────────────────────────────
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Track per-request latency, throughput, and error rate."""
    start = time.perf_counter()
    _metrics["total_requests"] += 1

    try:
        response = await call_next(request)
    except Exception:
        _metrics["total_errors"] += 1
        raise

    elapsed = time.perf_counter() - start
    _metrics["latency_sum"] += elapsed

    if response.status_code >= 400:
        _metrics["total_errors"] += 1

    logger.debug(
        "Request processed",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "latency_ms": round(elapsed * 1000, 2),
        },
    )
    return response

# ── Model Loading ────────────────────────────────────────────────────────────
def load_models():
    """Load all trained models into the global cache."""
    global vectorizer_cache, sbert_model

    # 1. TF-IDF Vectorizer
    vectorizer_path = cfg.model_dir / "tfidf_vectorizer.pkl"
    if vectorizer_path.exists():
        try:
            vectorizer_cache = joblib.load(vectorizer_path)
            logger.info("Loaded TF-IDF vectorizer")
        except Exception as e:
            logger.error(f"Failed to load TF-IDF vectorizer: {e}")

    # 2. TF-IDF classifiers
    for model_name in ["logistic_regression", "svm", "naive_bayes"]:
        model_path = cfg.model_dir / f"tfidf_{model_name}.pkl"
        if model_path.exists():
            try:
                models_cache["tfidf"][model_name] = joblib.load(model_path)
                logger.info(f"Loaded TF-IDF model: {model_name}")
            except Exception as e:
                logger.error(f"Failed to load TF-IDF model {model_name}: {e}")

    # 3. SBERT classifiers
    for scale in ["5k_2k", "20k_2k"]:
        models_cache["sbert"][scale] = {}
        for model_name in ["logistic_regression", "svm", "naive_bayes"]:
            model_path = cfg.model_dir / f"sbert_{scale}_{model_name}.pkl"
            if model_path.exists():
                try:
                    models_cache["sbert"][scale][model_name] = joblib.load(model_path)
                    logger.info(f"Loaded SBERT model ({scale}): {model_name}")
                except Exception as e:
                    logger.error(f"Failed to load SBERT model {model_name} ({scale}): {e}")

    # 4. Ensemble models
    for family in ["tfidf", "sbert"]:
        ensemble_path = cfg.model_dir / f"{family}_ensemble.pkl"
        if ensemble_path.exists():
            try:
                models_cache["ensemble"][family] = joblib.load(ensemble_path)
                logger.info(f"Loaded ensemble model: {family}")
            except Exception as e:
                logger.error(f"Failed to load ensemble model {family}: {e}")


# ══════════════════════════════════════════════════════════════════════════════
#  ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

# ── Dashboard ────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def get_dashboard(request: Request):
    """Serve the interactive MLOps dashboard."""
    return templates.TemplateResponse(request=request, name="index.html")

# ── Health Check ─────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    """Liveness / readiness probe for container orchestrators."""
    tfidf_count = len(models_cache["tfidf"])
    sbert_count = sum(len(v) for v in models_cache["sbert"].values())
    uptime = round(time.time() - _metrics["startup_time"], 1) if _metrics["startup_time"] else 0

    return {
        "status": "healthy",
        "version": app.version,
        "environment": settings.app_env,
        "uptime_seconds": uptime,
        "models_loaded": {
            "tfidf": tfidf_count,
            "sbert": sbert_count,
        },
        "vectorizer_ready": vectorizer_cache is not None,
    }

# ── System Metrics ───────────────────────────────────────────────────────────
@app.get("/api/system-metrics")
def system_metrics():
    """Return operational metrics for monitoring dashboards."""
    total = _metrics["total_requests"]
    errors = _metrics["total_errors"]
    avg_latency = (_metrics["latency_sum"] / total * 1000) if total > 0 else 0
    uptime = round(time.time() - _metrics["startup_time"], 1) if _metrics["startup_time"] else 0

    process = psutil.Process()
    mem = process.memory_info()

    return {
        "requests": {
            "total": total,
            "predictions": _metrics["total_predictions"],
            "errors": errors,
            "error_rate": round(errors / total, 4) if total > 0 else 0,
            "avg_latency_ms": round(avg_latency, 2),
        },
        "system": {
            "cpu_percent": psutil.cpu_percent(interval=0.1),
            "memory_rss_mb": round(mem.rss / 1024 / 1024, 1),
            "memory_vms_mb": round(mem.vms / 1024 / 1024, 1),
            "uptime_seconds": uptime,
        },
        "training": {
            "status": training_state["status"],
            "last_run": training_state["last_run"],
        },
    }

# ── Prediction (core logic) ──────────────────────────────────────────────────
def _predict_core(text: str, feature_family: str, model_type: str) -> dict:
    """Core prediction logic, used by both single and batch endpoints."""
    global vectorizer_cache, sbert_model

    text_cleaner = TextCleaner(
        remove_stopwords=cfg.remove_stopwords,
        remove_punctuation=cfg.remove_punctuation,
        remove_numbers=cfg.remove_numbers,
    )
    cleaned_text = text_cleaner.clean_text(text)

    results = {}
    class_labels = ["World", "Sports", "Business", "Sci/Tech"]

    if feature_family == "tfidf":
        if not vectorizer_cache:
            return {"error": "TF-IDF Vectorizer not loaded."}

        features = vectorizer_cache.transform([cleaned_text])
        models_to_run = (
            ["logistic_regression", "svm", "naive_bayes"]
            if model_type == "all"
            else [model_type]
        )

        # Include ensemble if available and requested
        if model_type in ("all", "ensemble") and "tfidf" in models_cache.get("ensemble", {}):
            models_to_run = [m for m in models_to_run if m != "ensemble"]
            models_to_run.append("ensemble")

        for name in models_to_run:
            if name == "ensemble":
                model = models_cache["ensemble"].get("tfidf")
            else:
                model = models_cache["tfidf"].get(name)
            if not model:
                if name != "ensemble":  # Don't report missing ensemble as error
                    results[name] = {"error": f"Model '{name}' not found."}
                continue

            pred_class = int(model.predict(features)[0])
            label_name = class_labels[pred_class]
            probs = _get_probabilities(model, features, class_labels, pred_class)
            results[name] = {"prediction": label_name, "probabilities": probs}

    elif feature_family == "sbert":
        if sbert_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                sbert_model = SentenceTransformer(cfg.sbert_model_name)
                logger.info("Lazy-loaded SentenceTransformer model")
            except Exception as e:
                logger.error(f"Failed to load SentenceTransformer: {e}")
                return {"error": f"Failed to load SentenceTransformer: {str(e)}"}

        scale = "20k_2k" if models_cache["sbert"].get("20k_2k") else "5k_2k"
        available_models = models_cache["sbert"].get(scale, {})

        if not available_models:
            return {"error": "SBERT models not loaded."}

        emb = sbert_model.encode([text], normalize_embeddings=cfg.sbert_normalize)
        models_to_run = (
            ["logistic_regression", "svm", "naive_bayes"]
            if model_type == "all"
            else [model_type]
        )

        if model_type in ("all", "ensemble") and "sbert" in models_cache.get("ensemble", {}):
            models_to_run = [m for m in models_to_run if m != "ensemble"]
            models_to_run.append("ensemble")

        for name in models_to_run:
            if name == "ensemble":
                model = models_cache["ensemble"].get("sbert")
            else:
                model = available_models.get(name)
            if not model:
                if name != "ensemble":
                    results[name] = {"error": f"Model '{name}' not found for scale {scale}."}
                continue

            pred_class = int(model.predict(emb)[0])
            label_name = class_labels[pred_class]
            probs = _get_probabilities(model, emb, class_labels, pred_class)
            results[name] = {"prediction": label_name, "probabilities": probs, "scale_used": scale}
    else:
        return {"error": f"Invalid feature family: {feature_family}"}

    return {
        "text": text,
        "cleaned_text": cleaned_text,
        "feature_family": feature_family,
        "results": results,
    }


@app.post("/api/predict")
def predict(request: PredictRequest):
    """Perform real-time inference on user text (with LRU caching)."""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    if request.feature_family not in ("tfidf", "sbert"):
        raise HTTPException(status_code=400, detail=f"Invalid feature family: {request.feature_family}")

    # Try cache first
    import json as _json
    cache_info_before = _cached_predict_single.cache_info()
    try:
        raw = _cached_predict_single(request.text, request.feature_family, request.model_type)
        result = _json.loads(raw)
    except Exception:
        result = _predict_core(request.text, request.feature_family, request.model_type)

    cache_info_after = _cached_predict_single.cache_info()
    if cache_info_after.hits > cache_info_before.hits:
        _metrics["cache_hits"] += 1

    if "error" in result and not "results" in result:
        raise HTTPException(status_code=503, detail=result["error"])

    _metrics["total_predictions"] += 1
    logger.info(f"Prediction completed: family={request.feature_family}, models={len(result.get('results', {}))}")
    return result


# ── Batch Prediction ─────────────────────────────────────────────────────────
@app.post("/api/predict/batch")
def predict_batch(request: BatchPredictRequest):
    """Batch prediction endpoint — classify multiple texts in one request."""
    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty.")

    if len(request.texts) > request.max_batch_size:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(request.texts)} exceeds max {request.max_batch_size}.",
        )

    if request.feature_family not in ("tfidf", "sbert"):
        raise HTTPException(status_code=400, detail=f"Invalid feature family: {request.feature_family}")

    results = []
    for text in request.texts:
        if not text.strip():
            results.append({"text": text, "error": "Empty text"})
            continue
        pred = _predict_core(text, request.feature_family, request.model_type)
        results.append(pred)

    _metrics["total_predictions"] += len(request.texts)
    logger.info(f"Batch prediction: {len(request.texts)} texts, family={request.feature_family}")

    return {
        "batch_size": len(request.texts),
        "feature_family": request.feature_family,
        "results": results,
    }


def _get_probabilities(model, features, class_labels: list, pred_class: int) -> dict:
    """Extract class probabilities from a scikit-learn model."""
    if hasattr(model, "predict_proba"):
        pred_probs = model.predict_proba(features)[0]
        return {class_labels[i]: float(pred_probs[i]) for i in range(len(class_labels))}
    elif hasattr(model, "decision_function"):
        dec = model.decision_function(features)[0]
        exp_dec = np.exp(dec - np.max(dec))
        s_probs = exp_dec / exp_dec.sum()
        return {class_labels[i]: float(s_probs[i]) for i in range(len(class_labels))}
    else:
        return {class_labels[i]: 1.0 if i == pred_class else 0.0 for i in range(len(class_labels))}


# ── Benchmark Metrics ────────────────────────────────────────────────────────
@app.get("/api/metrics")
def get_metrics():
    """Retrieve ML benchmark metrics from CSV output files."""
    tfidf_csv = cfg.table_dir / "tfidf_model_comparison.csv"
    bert_csv = cfg.table_dir / "bert_benchmark_summary.csv"

    response: Dict[str, list] = {"tfidf": [], "sbert": []}

    if tfidf_csv.exists():
        df = pd.read_csv(tfidf_csv)
        response["tfidf"] = df.to_dict(orient="records")

    if bert_csv.exists():
        df = pd.read_csv(bert_csv)
        response["sbert"] = df.to_dict(orient="records")

    return response

# ── EDA Data ─────────────────────────────────────────────────────────────────
@app.get("/api/eda-data")
def get_eda_data():
    """Serve static EDA data for dashboard visualisation."""
    return {
        "class_distribution": {
            "labels": ["World", "Sports", "Business", "Sci/Tech"],
            "counts": [30000, 30000, 30000, 30000],
        },
        "text_length": {
            "bins": ["0-20 words", "21-40 words", "41-60 words", "61-80 words", "80+ words"],
            "counts": [15, 62, 20, 2, 1],
        },
        "top_keywords": {
            "World": [("iraq", 450), ("un", 320), ("minister", 290), ("killed", 280), ("president", 270)],
            "Sports": [("game", 510), ("win", 420), ("team", 390), ("season", 350), ("cup", 310)],
            "Business": [("company", 490), ("stock", 460), ("market", 410), ("oil", 380), ("sales", 330)],
            "Sci/Tech": [("software", 430), ("microsoft", 390), ("computer", 350), ("web", 310), ("internet", 290)],
        },
    }


# ── Training Pipeline ────────────────────────────────────────────────────────
def run_training_job(mode: str):
    """Background training job — runs TF-IDF pipeline and SBERT benchmark."""
    global training_state
    training_state["status"] = "running"
    training_state["error"] = None
    logger.info(f"Training pipeline triggered (mode={mode})")

    try:
        interpreter = sys.executable

        logger.info("Step 1/2: Running agency workflow...")
        cmd_workflow = [interpreter, "scripts/run_agency_workflow.py", "fast" if mode == "demo" else "full"]
        res1 = subprocess.run(cmd_workflow, capture_output=True, text=True, cwd=str(PROJECT_ROOT), check=True)

        logger.info("Step 2/2: Running SBERT embedding benchmark...")
        cmd_embedding = [interpreter, "bert_benchmark.py"]
        res2 = subprocess.run(cmd_embedding, capture_output=True, text=True, cwd=str(PROJECT_ROOT), check=True)

        load_models()

        training_state["status"] = "completed"
        training_state["last_run"] = time.strftime("%Y-%m-%d %H:%M:%S")
        training_state["log_output"] = res1.stdout + "\n\n" + res2.stdout
        logger.info("Training pipeline completed successfully")

    except Exception as e:
        training_state["status"] = "failed"
        training_state["error"] = str(e)
        training_state["log_output"] = getattr(e, "stderr", str(e)) or str(e)
        logger.error(f"Training pipeline failed: {e}")

@app.post("/api/train")
def trigger_train(request: TrainRequest, background_tasks: BackgroundTasks):
    """Trigger an async model retraining job."""
    if training_state["status"] == "running":
        return JSONResponse(status_code=400, content={"message": "Training job is already running."})

    background_tasks.add_task(run_training_job, request.mode)
    return {"message": "Training pipeline started successfully.", "status": "running"}

@app.get("/api/train/status")
def get_train_status():
    """Check the status of the current or last training job."""
    return training_state

# ── Model Registry ───────────────────────────────────────────────────────────
@app.get("/api/models")
def list_models(feature_family: Optional[str] = None):
    """List all registered model versions with their metrics."""
    return {
        "models": model_registry.list_models(feature_family=feature_family),
        "best_tfidf": model_registry.get_best(feature_family="tfidf"),
        "best_sbert": model_registry.get_best(feature_family="sbert"),
    }


# ── Entrypoint ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=not settings.is_production,
    )
