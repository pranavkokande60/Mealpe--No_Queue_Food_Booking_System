import argparse
import os
import sys

BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from database.backup import create_database_backup, restore_sqlite_backup, verify_backup


def main():
    parser = argparse.ArgumentParser(description="Smart Canteen (MealPe) Database Backup & Recovery CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bak = sub.add_parser("backup", help="Create checksum-verified database backup")
    p_bak.add_argument("--tag", default="cli", help="Tag label for backup filename")

    p_ver = sub.add_parser("verify", help="Verify backup checksum and integrity")
    p_ver.add_argument("path", help="Path to backup file")

    p_res = sub.add_parser("restore", help="Restore a verified SQLite backup safely")
    p_res.add_argument("path", help="Path to backup .db file")
    p_res.add_argument("--dest", default=None, help="Optional target SQLite path")

    args = parser.parse_args()
    if args.command == "backup":
        res = create_database_backup(tag=args.tag)
        print(f"[OK] Backup created ({res['backend']}/{res['method']}): {res['backup_path']} ({res['size_bytes']} bytes, sha256={res['sha256'][:16]}...)")
    elif args.command == "verify":
        res = verify_backup(args.path)
        print(f"[OK] Backup verified: checksum_verified={res['checksum_verified']}, sha256={res['sha256'][:16]}...")
    elif args.command == "restore":
        res = restore_sqlite_backup(args.path, destination_db_path=args.dest)
        print(f"[OK] Restored to {res['destination']} (sha256={res['sha256'][:16]}...)")


if __name__ == "__main__":
    main()
