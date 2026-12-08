"""
MealPe Credential Audit & Safe Rotation Utility.
Checks for exposed historical demo password hashes and safely rotates or assigns
strong password hashes without printing secrets, tokens, or password hashes to logs.
"""

import argparse
import concurrent.futures
import getpass
import os
import secrets
import sys
from typing import Any, Dict, List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import Config  # noqa: E402
from database.db import _try_postgres_connection  # noqa: E402
from utils.security import hash_password, validate_password_strength, verify_password  # noqa: E402

KNOWN_EXPOSED_DEMO_PASSWORDS = (
    "Admin@123",
    "Staff@123",
    "Student@123",
    "admin123",
    "staff123",
    "student123",
)


def _is_exposed_hash(ph: str) -> bool:
    if not ph or ph.startswith("!LOCKED"):
        return False
    return any(verify_password(pw, ph)[0] for pw in KNOWN_EXPOSED_DEMO_PASSWORDS)


def _sqlite_audit_or_rotate(sqlite_path: str, rotate: bool = False) -> Dict[str, Any]:
    import sqlite3

    if not os.path.isfile(sqlite_path):
        return {"backend": "sqlite", "available": False, "total": 0, "exposed": 0, "rotated": 0}

    conn = sqlite3.connect(sqlite_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute("SELECT id, email, role, password_hash FROM users").fetchall()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            flags = list(pool.map(lambda r: _is_exposed_hash(str(r["password_hash"] or "")), rows))
        exposed_ids = [int(r["id"]) for r, is_exp in zip(rows, flags) if is_exp]

        rotated = 0
        if rotate and exposed_ids:
            for uid in exposed_ids:
                new_hash = hash_password(secrets.token_urlsafe(24))
                conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, uid))
                rotated += 1
            conn.commit()
            rows_after = conn.execute("SELECT password_hash FROM users").fetchall()
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                remaining = sum(1 for x in pool.map(lambda r: _is_exposed_hash(str(r["password_hash"] or "")), rows_after) if x)
        else:
            remaining = len(exposed_ids)

        return {
            "backend": "sqlite",
            "available": True,
            "total": len(rows),
            "exposed_before": len(exposed_ids),
            "rotated": rotated,
            "exposed_after": remaining,
        }
    finally:
        conn.close()


def _postgres_audit_or_rotate(rotate: bool = False) -> Dict[str, Any]:
    conn = _try_postgres_connection()
    if conn is None:
        return {"backend": "postgres", "available": False, "total": 0, "exposed": 0, "rotated": 0}

    try:
        cur = conn.cursor()
        cur.execute("SELECT id, email, role, password_hash FROM users")
        rows = cur.fetchall()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            flags = list(pool.map(lambda row: _is_exposed_hash(str(row[3] or "")), rows))
        exposed_ids = [int(row[0]) for row, is_exp in zip(rows, flags) if is_exp]

        rotated = 0
        if rotate and exposed_ids:
            for uid in exposed_ids:
                new_hash = hash_password(secrets.token_urlsafe(24))
                cur.execute("UPDATE users SET password_hash = %s WHERE id = %s", (new_hash, uid))
                rotated += 1
            conn.commit()
            cur.execute("SELECT password_hash FROM users")
            rows_after = cur.fetchall()
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                remaining = sum(1 for x in pool.map(lambda row: _is_exposed_hash(str(row[0] or "")), rows_after) if x)
        else:
            remaining = len(exposed_ids)

        cur.close()
        return {
            "backend": "postgres",
            "available": True,
            "total": len(rows),
            "exposed_before": len(exposed_ids),
            "rotated": rotated,
            "exposed_after": remaining,
        }
    finally:
        conn.close()


def _set_password(email: str, password: str, target: str) -> int:
    pw_err = validate_password_strength(password)
    if pw_err:
        print(f"[ERROR] {pw_err}")
        return 2

    new_hash = hash_password(password)
    updated_any = False

    if target in ("sqlite", "all") and os.path.isfile(Config.SQLITE_PATH):
        import sqlite3
        conn = sqlite3.connect(Config.SQLITE_PATH)
        try:
            cur = conn.execute("UPDATE users SET password_hash = ? WHERE LOWER(email) = LOWER(?)", (new_hash, email.strip()))
            conn.commit()
            if cur.rowcount > 0:
                updated_any = True
                print(f"[OK] Updated SQLite credentials for {email.strip()}")
        finally:
            conn.close()

    if target in ("postgres", "all"):
        pg = _try_postgres_connection()
        if pg is not None:
            try:
                cur = pg.cursor()
                cur.execute("UPDATE users SET password_hash = %s WHERE LOWER(email) = LOWER(%s)", (new_hash, email.strip()))
                pg.commit()
                if cur.rowcount > 0:
                    updated_any = True
                    print(f"[OK] Updated PostgreSQL credentials for {email.strip()}")
                cur.close()
            finally:
                pg.close()

    if not updated_any:
        print(f"[WARN] No matching account found for {email.strip()}")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MealPe Credential Audit & Safe Rotation Tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Audit databases for exposed demo credentials (counts only)")
    p_audit.add_argument("--target", choices=["sqlite", "postgres", "all"], default="all")

    p_rot = sub.add_parser("rotate-exposed", help="Rotate every exposed demo password to a unique random CSPRNG credential")
    p_rot.add_argument("--target", choices=["sqlite", "postgres", "all"], default="all")

    p_set = sub.add_parser("set-password", help="Set a strong password interactively or via environment variable")
    p_set.add_argument("--email", required=True)
    p_set.add_argument("--password-env", default="", help="Optional environment variable holding the new password")
    p_set.add_argument("--target", choices=["sqlite", "postgres", "all"], default="all")

    args = parser.parse_args()

    if args.cmd in ("audit", "rotate-exposed"):
        do_rotate = args.cmd == "rotate-exposed"
        if args.target in ("sqlite", "all"):
            res = _sqlite_audit_or_rotate(Config.SQLITE_PATH, rotate=do_rotate)
            print(f"[SQLite] available={res['available']} total={res.get('total', 0)} "
                  f"exposed_before={res.get('exposed_before', 0)} rotated={res.get('rotated', 0)} "
                  f"exposed_after={res.get('exposed_after', 0)}")
        if args.target in ("postgres", "all"):
            res = _postgres_audit_or_rotate(rotate=do_rotate)
            print(f"[PostgreSQL] available={res['available']} total={res.get('total', 0)} "
                  f"exposed_before={res.get('exposed_before', 0)} rotated={res.get('rotated', 0)} "
                  f"exposed_after={res.get('exposed_after', 0)}")
        return 0

    if args.cmd == "set-password":
        pw = os.environ.get(args.password_env, "") if args.password_env else ""
        if not pw:
            pw = getpass.getpass("Enter new password: ")
            confirm = getpass.getpass("Confirm new password: ")
            if pw != confirm:
                print("[ERROR] Passwords do not match.")
                return 2
        return _set_password(args.email, pw, args.target)

    return 1


if __name__ == "__main__":
    sys.exit(main())
