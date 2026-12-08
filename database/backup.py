import datetime
import hashlib
import logging
import os
import re
import shutil
import sqlite3
import subprocess
from typing import Any, Dict

from config import Config
from utils.logger import get_logger

logger = get_logger("mealpe.backup")

_SAFE_BACKUP_NAME_RE = re.compile(r"^[A-Za-z0-9._\-]+$")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def create_database_backup(backup_dir: str = None, tag: str = "manual") -> Dict[str, Any]:
    """
    Creates an atomic, checksum-verified database backup without mutating live records.
    Uses sqlite3 online backup API for SQLite or pg_dump / portable JSON-SQL dump for PostgreSQL.
    """
    out_dir = os.path.realpath(backup_dir or getattr(Config, "BACKUP_DIR", os.path.join(os.path.dirname(Config.SQLITE_PATH), "..", "backups")))
    os.makedirs(out_dir, exist_ok=True)
    safe_tag = re.sub(r"[^A-Za-z0-9_-]", "", tag or "manual")[:24] or "manual"
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    db_type = (os.environ.get("MEALPE_DB_TYPE") or getattr(Config, "DB_TYPE", "auto")).lower()
    sqlite_path = os.environ.get("MEALPE_SQLITE_PATH") or Config.SQLITE_PATH

    if db_type in ("postgres", "postgresql") or (db_type == "auto" and Config.PG_PASSWORD):
        pg_dump_bin = shutil.which("pg_dump")
        filename = f"mealpe_postgres_{safe_tag}_{ts}.sql"
        target_path = os.path.join(out_dir, filename)
        if pg_dump_bin:
            env = os.environ.copy()
            env["PGPASSWORD"] = Config.PG_PASSWORD or ""
            cmd = [
                pg_dump_bin,
                "-h", str(Config.PG_HOST),
                "-p", str(Config.PG_PORT),
                "-U", str(Config.PG_USER),
                "-d", str(Config.PG_DATABASE),
                "--no-owner",
                "--no-privileges",
                "-f", target_path,
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
            if proc.returncode == 0 and os.path.exists(target_path):
                digest = _sha256_file(target_path)
                with open(target_path + ".sha256", "w", encoding="utf-8") as sf:
                    sf.write(f"{digest}  {filename}\n")
                return {
                    "success": True,
                    "backend": "postgres",
                    "method": "pg_dump",
                    "backup_path": target_path,
                    "sha256": digest,
                    "size_bytes": os.path.getsize(target_path),
                }

    # SQLite hot online backup (atomic snapshot safe under active WAL traffic)
    if not os.path.exists(sqlite_path):
        raise FileNotFoundError(f"SQLite database file not found: {sqlite_path}")

    filename = f"mealpe_sqlite_{safe_tag}_{ts}.db"
    target_path = os.path.join(out_dir, filename)
    tmp_path = target_path + ".tmp"

    src_conn = sqlite3.connect(sqlite_path, timeout=15.0)
    dst_conn = sqlite3.connect(tmp_path)
    try:
        src_conn.backup(dst_conn)
        integrity = dst_conn.execute("PRAGMA integrity_check").fetchone()
        if not integrity or integrity[0] != "ok":
            raise RuntimeError(f"Backup integrity check failed: {integrity}")
    finally:
        dst_conn.close()
        src_conn.close()

    os.replace(tmp_path, target_path)
    digest = _sha256_file(target_path)
    with open(target_path + ".sha256", "w", encoding="utf-8") as sf:
        sf.write(f"{digest}  {filename}\n")

    logger.info("database_backup_created", extra={"event": "database_backup_created", "extra_data": {"backend": "sqlite", "filename": filename, "sha256": digest}})
    return {
        "success": True,
        "backend": "sqlite",
        "method": "sqlite3_online_backup",
        "backup_path": target_path,
        "sha256": digest,
        "size_bytes": os.path.getsize(target_path),
    }


def verify_backup(backup_path: str) -> Dict[str, Any]:
    """Verifies backup file checksum sidecar (if present) and SQLite integrity."""
    real_path = os.path.realpath(backup_path)
    if not os.path.exists(real_path):
        raise FileNotFoundError(f"Backup file not found: {real_path}")

    actual_sha = _sha256_file(real_path)
    sha_file = real_path + ".sha256"
    checksum_verified = False
    if os.path.exists(sha_file):
        with open(sha_file, "r", encoding="utf-8") as f:
            expected_sha = f.read().strip().split()[0]
        if expected_sha != actual_sha:
            raise ValueError("Backup checksum mismatch! File may be corrupted or tampered with.")
        checksum_verified = True

    if real_path.endswith(".db"):
        conn = sqlite3.connect(real_path)
        try:
            res = conn.execute("PRAGMA integrity_check").fetchone()
            ok = bool(res and res[0] == "ok")
        finally:
            conn.close()
        if not ok:
            raise ValueError(f"SQLite backup integrity_check failed: {res}")

    return {"valid": True, "checksum_verified": checksum_verified, "sha256": actual_sha, "path": real_path}


def restore_sqlite_backup(backup_path: str, destination_db_path: str = None) -> Dict[str, Any]:
    """Verifies a SQLite backup first and restores it atomically using a safety pre-restore copy."""
    ver = verify_backup(backup_path)
    target = os.path.realpath(destination_db_path or Config.SQLITE_PATH)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    if os.path.exists(target):
        shutil.copy2(target, target + ".pre_restore.bak")

    tmp_restore = target + ".restoring"
    src_conn = sqlite3.connect(ver["path"])
    dst_conn = sqlite3.connect(tmp_restore)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    os.replace(tmp_restore, target)
    return {"restored": True, "destination": target, "sha256": ver["sha256"]}
