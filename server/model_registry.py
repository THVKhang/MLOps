"""
Model Version Registry for AG News MLOps system.

Tracks metadata for every trained model: version, metrics, file path, hash.
Supports listing, querying, and rollback operations via a JSON-backed store.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("ag_news.registry")


@dataclass
class ModelRecord:
    """Metadata for a single trained model artifact."""

    name: str                      # e.g. "tfidf_logistic_regression"
    version: str                   # e.g. "v1.0"
    feature_family: str            # "tfidf" | "sbert"
    model_type: str                # "logistic_regression" | "svm" | "naive_bayes" | "ensemble"
    file_path: str                 # relative path to .pkl file
    file_hash: str = ""            # SHA-256 of model file
    train_date: str = ""           # ISO timestamp
    train_size: int = 0
    test_size: int = 0
    accuracy: float = 0.0
    f1_weighted: float = 0.0
    precision_weighted: float = 0.0
    recall_weighted: float = 0.0
    status: str = "active"         # "active" | "archived" | "candidate"
    metadata: Dict = field(default_factory=dict)


class ModelRegistry:
    """JSON-backed model version registry."""

    def __init__(self, registry_path: str | Path = "models/registry.json"):
        self.path = Path(registry_path)
        self._records: List[ModelRecord] = []
        self._load()

    def _load(self) -> None:
        """Load registry from disk."""
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self._records = [ModelRecord(**r) for r in data]
                logger.debug(f"Registry loaded: {len(self._records)} records")
            except Exception as e:
                logger.warning(f"Failed to load registry: {e}")
                self._records = []

    def _save(self) -> None:
        """Persist registry to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = [asdict(r) for r in self._records]
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _file_hash(filepath: str | Path) -> str:
        """Compute SHA-256 of a file."""
        path = Path(filepath)
        if not path.exists():
            return ""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:16]  # short hash for readability

    def register(
        self,
        name: str,
        feature_family: str,
        model_type: str,
        file_path: str | Path,
        metrics: Dict[str, float] | None = None,
        train_size: int = 0,
        test_size: int = 0,
        status: str = "active",
        extra_metadata: Dict | None = None,
    ) -> ModelRecord:
        """Register a new model version."""
        metrics = metrics or {}
        version = f"v{len([r for r in self._records if r.name == name]) + 1}"

        record = ModelRecord(
            name=name,
            version=version,
            feature_family=feature_family,
            model_type=model_type,
            file_path=str(file_path),
            file_hash=self._file_hash(file_path),
            train_date=time.strftime("%Y-%m-%dT%H:%M:%S"),
            train_size=train_size,
            test_size=test_size,
            accuracy=metrics.get("accuracy", 0.0),
            f1_weighted=metrics.get("f1_weighted", metrics.get("f1", 0.0)),
            precision_weighted=metrics.get("precision_weighted", metrics.get("precision", 0.0)),
            recall_weighted=metrics.get("recall_weighted", metrics.get("recall", 0.0)),
            status=status,
            metadata=extra_metadata or {},
        )

        self._records.append(record)
        self._save()
        logger.info(f"Registered model: {name} {version} (f1={record.f1_weighted:.4f})")
        return record

    def list_models(self, feature_family: str | None = None, status: str | None = None) -> List[Dict]:
        """List all registered models, optionally filtered."""
        results = self._records
        if feature_family:
            results = [r for r in results if r.feature_family == feature_family]
        if status:
            results = [r for r in results if r.status == status]
        return [asdict(r) for r in results]

    def get_best(self, feature_family: str | None = None, metric: str = "f1_weighted") -> Optional[Dict]:
        """Get the best model by a given metric."""
        candidates = [r for r in self._records if r.status == "active"]
        if feature_family:
            candidates = [r for r in candidates if r.feature_family == feature_family]
        if not candidates:
            return None
        best = max(candidates, key=lambda r: getattr(r, metric, 0.0))
        return asdict(best)

    def archive(self, name: str, version: str) -> bool:
        """Archive a specific model version (soft delete)."""
        for r in self._records:
            if r.name == name and r.version == version:
                r.status = "archived"
                self._save()
                logger.info(f"Archived model: {name} {version}")
                return True
        return False

    def to_summary(self) -> List[Dict]:
        """Return a concise summary for API responses."""
        return [
            {
                "name": r.name,
                "version": r.version,
                "feature_family": r.feature_family,
                "model_type": r.model_type,
                "accuracy": r.accuracy,
                "f1": r.f1_weighted,
                "train_date": r.train_date,
                "status": r.status,
            }
            for r in self._records
        ]
