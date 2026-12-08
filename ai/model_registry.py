import os
import json
import shutil
import pickle
import hashlib
import logging
import datetime
import threading
from typing import Any, Dict, List, Optional
from config import Config

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Versioned AI/ML Model Registry with Immutable Snapshots & Rollback:
    - Stores active artifact + up to 5 immutable archived snapshots per model key
    - Tracks dataset_version SHA-256 fingerprint, feature distributions, hyperparameters & metrics
    - Supports instant rollback_model(model_key, snapshot_id) without restarting Flask
    """

    MAX_HISTORY = 5

    def __init__(self, models_dir: Optional[str] = None):
        self._lock = threading.RLock()
        self.models_dir = models_dir or Config.AI_MODELS_DIR
        self.archive_dir = os.path.join(self.models_dir, "archive")
        self.registry_path = os.path.join(self.models_dir, "registry.json")
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.archive_dir, exist_ok=True)
        self._registry = self._load_registry()

    def _load_registry(self) -> Dict[str, Any]:
        with self._lock:
            if os.path.exists(self.registry_path):
                try:
                    with open(self.registry_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if isinstance(data, dict):
                        data.setdefault("models", {})
                        data.setdefault("history", {})
                        return data
                except Exception as exc:
                    logger.warning("Failed to parse model registry metadata: %s", exc)
            return {"models": {}, "history": {}, "updated_at": None}

    def _save_registry(self) -> None:
        with self._lock:
            os.makedirs(self.models_dir, exist_ok=True)
            self._registry["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            tmp_path = self.registry_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._registry, f, indent=2, default=str)
            os.replace(tmp_path, self.registry_path)

    @staticmethod
    def compute_dataset_fingerprint(payload: Any) -> str:
        """Generates deterministic SHA-256 short digest for training dataset provenance."""
        try:
            raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
            return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]
        except Exception:
            return "sha256:unknown"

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
        """Serializes active model atomically, archives a rollback snapshot, and updates lineage."""
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.archive_dir, exist_ok=True)

        artifact_path = os.path.join(self.models_dir, artifact_filename)
        tmp_artifact = artifact_path + ".tmp"
        with open(tmp_artifact, "wb") as f:
            pickle.dump(model_obj, f)
        os.replace(tmp_artifact, artifact_path)

        ts_compact = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        snapshot_id = f"{model_key}_v{version}_{ts_compact}"
        snapshot_filename = f"{snapshot_id}.pkl"
        snapshot_path = os.path.join(self.archive_dir, snapshot_filename)
        try:
            shutil.copy2(artifact_path, snapshot_path)
        except Exception:
            snapshot_filename = artifact_filename

        ds_info = dict(dataset_info or {})
        ds_info.setdefault("dataset_version", self.compute_dataset_fingerprint(ds_info))

        entry = {
            "model_key": model_key,
            "version": version,
            "snapshot_id": snapshot_id,
            "snapshot_filename": snapshot_filename,
            "artifact_filename": artifact_filename,
            "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "algorithm": algorithm,
            "hyperparameters": hyperparameters,
            "feature_names": feature_names,
            "dataset_info": ds_info,
            "metrics": metrics,
            "baseline_metrics": baseline_metrics or {},
            "extra": extra_metadata or {},
        }

        with self._lock:
            self._registry = self._load_registry()
            self._registry.setdefault("models", {})[model_key] = entry
            hist_list = self._registry.setdefault("history", {}).setdefault(model_key, [])
            hist_list.insert(0, entry)

            # Keep bounded history and clean old snapshot binaries
            for evicted in hist_list[self.MAX_HISTORY:]:
                old_file = evicted.get("snapshot_filename")
                if old_file and old_file != artifact_filename:
                    old_path = os.path.join(self.archive_dir, old_file)
                    if os.path.exists(old_path):
                        try:
                            os.remove(old_path)
                        except Exception:
                            pass
            self._registry["history"][model_key] = hist_list[:self.MAX_HISTORY]
            self._save_registry()
            return entry

    def rollback_model(self, model_key: str, target_snapshot_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Rolls back a registered model to a previous immutable archived snapshot.
        If target_snapshot_id is omitted, selects the most recent prior snapshot.
        """
        with self._lock:
            self._registry = self._load_registry()
            hist_list = self._registry.get("history", {}).get(model_key, [])
            if len(hist_list) < 2 and not target_snapshot_id:
                raise ValueError(f"No prior archived snapshot available to roll back '{model_key}'.")

            current_snap = (self._registry.get("models", {}).get(model_key) or {}).get("snapshot_id")
            chosen = None
            if target_snapshot_id:
                chosen = next((h for h in hist_list if h.get("snapshot_id") == target_snapshot_id), None)
            else:
                chosen = next((h for h in hist_list if h.get("snapshot_id") != current_snap), None)

            if not chosen:
                raise ValueError("Target rollback snapshot not found.")

            snap_path = os.path.join(self.archive_dir, chosen["snapshot_filename"])
            if not os.path.exists(snap_path):
                raise FileNotFoundError(f"Archived snapshot file missing: {snap_path}")

            active_path = os.path.join(self.models_dir, chosen["artifact_filename"])
            tmp_path = active_path + ".tmp"
            shutil.copy2(snap_path, tmp_path)
            os.replace(tmp_path, active_path)

            restored_entry = dict(chosen)
            restored_entry["rolled_back_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            self._registry["models"][model_key] = restored_entry
            self._save_registry()
            return restored_entry

    def verify_artifact_integrity(self, artifact_filename: str) -> bool:
        """Checks whether an active model artifact exists and deserializes cleanly."""
        with self._lock:
            path = os.path.join(self.models_dir, artifact_filename)
            if not os.path.isfile(path) or os.path.getsize(path) <= 0:
                return False
            try:
                with open(path, "rb") as f:
                    pickle.load(f)
                return True
            except Exception as exc:
                logger.warning("Artifact integrity verification failed for %s: %s", artifact_filename, exc)
                return False

    def load_artifact(self, artifact_filename: str) -> Optional[Any]:
        with self._lock:
            path = os.path.join(self.models_dir, artifact_filename)
            if os.path.exists(path):
                try:
                    with open(path, "rb") as f:
                        return pickle.load(f)
                except Exception as exc:
                    logger.warning(
                        "Failed to load active artifact %s (%s); searching archived snapshots for recovery.",
                        artifact_filename, exc,
                    )

            # Recovery fallback: check archived snapshots matching artifact_filename
            registry = self._load_registry()
            candidate_snaps = []
            for hist_list in (registry.get("history") or {}).values():
                for entry in (hist_list or []):
                    if entry.get("artifact_filename") == artifact_filename and entry.get("snapshot_filename"):
                        candidate_snaps.append(os.path.join(self.archive_dir, entry["snapshot_filename"]))

            for snap_path in candidate_snaps:
                if os.path.isfile(snap_path) and snap_path != path:
                    try:
                        with open(snap_path, "rb") as f:
                            obj = pickle.load(f)
                        tmp_path = path + ".tmp"
                        shutil.copy2(snap_path, tmp_path)
                        os.replace(tmp_path, path)
                        logger.warning("Recovered corrupted artifact %s from snapshot %s", artifact_filename, os.path.basename(snap_path))
                        return obj
                    except Exception:
                        continue
            return None

    def get_model_metadata(self, model_key: str) -> Optional[Dict[str, Any]]:
        self._registry = self._load_registry()
        return self._registry.get("models", {}).get(model_key)

    def get_model_history(self, model_key: str) -> List[Dict[str, Any]]:
        self._registry = self._load_registry()
        return self._registry.get("history", {}).get(model_key, [])

    def list_all_models(self) -> Dict[str, Any]:
        self._registry = self._load_registry()
        return self._registry.get("models", {})


model_registry = ModelRegistry()
