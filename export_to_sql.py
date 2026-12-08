import argparse
import os
import sys

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from database.backup import create_database_backup


def dump_to_sql():
    parser = argparse.ArgumentParser(description="Create verified MealPe database backup")
    parser.add_argument("--tag", default="export", help="Optional tag for backup artifact")
    args = parser.parse_args()
    res = create_database_backup(tag=args.tag)
    print(f"Generated verified backup ({res['backend']}/{res['method']}) at: {res['backup_path']}")


if __name__ == "__main__":
    dump_to_sql()
