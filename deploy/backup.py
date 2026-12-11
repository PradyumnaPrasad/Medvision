"""Archive Medvision data with a consistent SQLite online backup (no credentials)."""

import argparse
import os
import sqlite3
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.data.resolve(strict=True)
    destination = args.output.resolve()
    if destination == source or source in destination.parents:
        raise SystemExit("Backup output must be outside the data directory.")
    database = source / "medvision.db"
    if not database.is_file():
        raise SystemExit("Medvision database was not found.")
    destination.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.umask(0o077)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    archive = destination / f"medvision-{stamp}.tar.gz"
    with tempfile.TemporaryDirectory() as temp:
        snapshot = Path(temp) / "medvision.db"
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as live:
            with sqlite3.connect(snapshot) as backup:
                live.backup(backup)
                if backup.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise SystemExit("Backup database integrity check failed.")
        with tarfile.open(archive, "w:gz") as output:
            output.add(snapshot, arcname="data/medvision.db")
            for item in source.iterdir():
                if item.name.startswith("medvision.db") or item.name == "preview":
                    continue
                output.add(item, arcname=f"data/{item.name}")
    print(archive)


if __name__ == "__main__":
    main()
