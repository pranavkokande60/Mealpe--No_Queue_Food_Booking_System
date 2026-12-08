import os
import json
import pickle
import datetime
from typing import Any, Dict, List, Optional
from config import Config


class ModelRegistry:
    """
    Versioned AI/ML Model Registry & Metadata Store.
    Tracks model artifacts, dataset provenance (real vs fallback), feature definitions,
    hyperparameters, evaluation metrics, and baseline-vs-improved benchmarks.
    """

    def __init__(self, models_dir: Optional[str] = None):
        self.models_dir = models_dir or Config.AI_MODELS_DIR
        self.registry_path = os.path.join(self.models_dir, "registry.json")
        os.makedirs(self.models_dir, exist_ok=True)
        self._registry = self._load_registry()

    def _load_registry(self) -> Dict[str, Any]:
        if os.path.exists(self.registry_path):
            try:
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {"models": {}, "updated_at": None}

    def _save_registry(self) -> None:
        os.makedirs(self.models_dir, exist_ok=True)
        self._registry["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        tmp_path = self.registry_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._registry, f, indent=2, default=str)
        os.replace(tmp_path, self.registry_path)

    def register_model(
        self,
        model_key: str,
        artifact_filename: str,
        model_obj: Any,
        version: str,
        algorithm: str,
        hyperparameters: Dict[str, Any],
        feature_names: List[str],
        dataset_info: Dict[str, Any],
        metrics: Dict[str, Any],
        baseline_metrics: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Serializes model bundle atomically and records full lineage metadata."""
        os.makedirs(self.models_dir, exist_ok=True)
        artifact_path = os.path.join(self.models_dir, artifact_filename)
        tmp_artifact = artifact_path + ".tmp"
        with open(tmp_artifact, "wb") as f:
            pickle.dump(model_obj, f)
        os.replace(tmp_artifact, artifact_path)

        entry = {
            "model_key": model_key,
            "version": version,
            "artifact_filename": artifact_filename,
            "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "algorithm": algorithm,
            "hyperparameters": hyperparameters,
            "feature_names": feature_names,
            "dataset_info": dataset_info,
            "metrics": metrics,
            "baseline_metrics": baseline_metrics or {},
            "extra": extra_metadata or {},
        }
        self._registry.setdefault("models", {})[model_key] = entry
        self._save_registry()
        return entry

    def load_artifact(self, artifact_filename: str) -> Optional[Any]:
        path = os.path.join(self.models_dir, artifact_filename)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def get_model_metadata(self, model_key: str) -> Optional[Dict[str, Any]]:
        self._registry = self._load_registry()
        return self._registry.get("models", {}).get(model_key)

    def list_all_models(self) -> Dict[str, Any]:
        self._registry = self._load_registry()
        return self._registry.get("models", {})


model_registry = ModelRegistry()
