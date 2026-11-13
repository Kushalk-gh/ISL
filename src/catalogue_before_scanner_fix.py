import argparse
import sqlite3
import re
from pathlib import Path

try:
    import cv2
except ImportError:
    cv2 = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "database" / "isl_catalog.db"
SCHEMA_PATH = PROJECT_ROOT / "database" / "schema.sql"

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"
}


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def get_video_records(extensions=None):
    """
    Retrieve registered local video records from SQLite.
    Only return records whose local video files currently exist.
    """
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT
                v.video_id,
                v.filename,
                v.relative_path,
                v.local_path,
                v.gloss,
                v.gloss_status,
                v.file_extension,
                d.dataset_name
            FROM videos v
            JOIN datasets d ON d.dataset_id = v.dataset_id
            WHERE d.source_type = 'local'
              AND v.local_path IS NOT NULL
            ORDER BY d.dataset_name, v.filename
            """
        ).fetchall()

    records = []

    allowed_extensions = (
        {ext.lower() for ext in extensions}
        if extensions is not None else None
    )

    for row in rows:
        path = Path(row["local_path"])

        if not path.is_file():
            continue

        if allowed_extensions and path.suffix.lower() not in allowed_extensions:
            continue

        records.append(dict(row))

    return records


def get_video_paths(extensions=None):
    """
    Return existing local video paths registered in SQLite.
    """
    return [
        Path(record["local_path"])
        for record in get_video_records(extensions)
    ]


def initialize_database():
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    with connect() as conn:
        conn.executescript(schema)
    print(f"Database initialized: {DB_PATH}")


def filename_to_gloss(filename):
    stem = Path(filename).stem.upper()
    stem = re.sub(r"[^A-Z0-9]+", "_", stem)
    return stem.strip("_") or None


def read_video_metadata(path):
    metadata = {
        "duration_seconds": None,
        "fps": None,
        "width": None,
        "height": None,
    }

    if cv2 is None:
        return metadata

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return metadata

    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)

    if fps and fps > 0:
        metadata["fps"] = round(float(fps), 3)
        if frames and frames > 0:
            metadata["duration_seconds"] = round(
                float(frames / fps), 3
            )

    if width and width > 0:
        metadata["width"] = int(width)

    if height and height > 0:
        metadata["height"] = int(height)

    capture.release()
    return metadata


def scan_local_videos(folder):
    root = Path(folder).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Video folder does not exist: {root}")

    discovered = 0
    updated = 0
    skipped = 0

    with connect() as conn:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue

            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            try:
                stat = path.stat()
                relative_path = path.relative_to(root).as_posix()

                # Use the first directory below the scan root as
                # the dataset category. Files at root use root name.
                parts = Path(relative_path).parts
                dataset_name = parts[0] if len(parts) > 1 else root.name

                dataset_folder = (
                    root / parts[0] if len(parts) > 1 else root
                )

                conn.execute(
                    """
                    INSERT INTO datasets (
                        dataset_name, source_type, local_folder_path
                    )
                    VALUES (?, 'local', ?)
                    ON CONFLICT(dataset_name, source_type)
                    DO UPDATE SET
                        local_folder_path = excluded.local_folder_path,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (dataset_name, str(dataset_folder))
                )

                dataset = conn.execute(
                    """
                    SELECT dataset_id FROM datasets
                    WHERE dataset_name = ? AND source_type = 'local'
                    """,
                    (dataset_name,)
                ).fetchone()

                metadata = read_video_metadata(path)

                existing = conn.execute(
                    """
                    SELECT video_id, file_size_bytes, modified_time
                    FROM videos
                    WHERE dataset_id = ? AND relative_path = ?
                    """,
                    (dataset["dataset_id"], relative_path)
                ).fetchone()

                values = (
                    dataset["dataset_id"],
                    path.name,
                    relative_path,
                    str(path),
                    filename_to_gloss(path.name),
                    path.suffix.lower(),
                    stat.st_size,
                    stat.st_mtime,
                    metadata["duration_seconds"],
                    metadata["fps"],
                    metadata["width"],
                    metadata["height"],
                )

                if existing:
                    conn.execute(
                        """
                        UPDATE videos SET
                            filename = ?,
                            local_path = ?,
                            gloss = CASE
                                WHEN gloss_status = 'verified' THEN gloss
                                ELSE ?
                            END,
                            file_extension = ?,
                            file_size_bytes = ?,
                            modified_time = ?,
                            duration_seconds = ?,
                            fps = ?,
                            width = ?,
                            height = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE video_id = ?
                        """,
                        (
                            path.name, str(path),
                            filename_to_gloss(path.name),
                            path.suffix.lower(), stat.st_size,
                            stat.st_mtime,
                            metadata["duration_seconds"],
                            metadata["fps"],
                            metadata["width"],
                            metadata["height"],
                            existing["video_id"],
                        )
                    )
                    updated += 1
                else:
                    conn.execute(
                        """
                        INSERT INTO videos (
                            dataset_id, filename, relative_path, local_path,
                            gloss, file_extension, file_size_bytes,
                            modified_time, duration_seconds, fps, width, height
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        values
                    )
                    discovered += 1

            except (OSError, sqlite3.Error) as exc:
                skipped += 1
                print(f"Skipped {path}: {exc}")

    print("\nLocal scan completed.")
    print(f"New videos registered: {discovered}")
    print(f"Existing records updated: {updated}")
    print(f"Files skipped: {skipped}")


def search_videos(query):
    term = query.strip().upper()

    with connect() as conn:
        rows = conn.execute(
            """
            SELECT
                v.video_id,
                v.gloss,
                v.filename,
                d.dataset_name,
                v.local_path,
                v.gloss_status,
                v.file_size_bytes,
                v.duration_seconds
            FROM videos v
            JOIN datasets d ON d.dataset_id = v.dataset_id
            WHERE UPPER(v.gloss) LIKE ?
               OR UPPER(v.filename) LIKE ?
            ORDER BY
                CASE WHEN UPPER(v.gloss) = ? THEN 0 ELSE 1 END,
                d.dataset_name,
                v.filename
            LIMIT 50
            """,
            (f"%{term}%", f"%{term}%", term)
        ).fetchall()

    if not rows:
        print("No matching videos found.")
        return

    for row in rows:
        size_mb = (
            row["file_size_bytes"] / (1024 * 1024)
            if row["file_size_bytes"] is not None else 0
        )
        duration = row["duration_seconds"]
        duration_text = f"{duration:.2f}s" if duration else "Unknown"

        print(
            f'\nID: {row["video_id"]} | '
            f'Gloss: {row["gloss"]} | '
            f'Dataset: {row["dataset_name"]}'
        )
        print(f'File: {row["filename"]}')
        print(f'Status: {row["gloss_status"]}')
        print(f'Size: {size_mb:.2f} MB | Duration: {duration_text}')
        print(f'Path: {row["local_path"]}')


def show_stats():
    with connect() as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(file_size_bytes), 0) AS bytes,
                SUM(CASE WHEN gloss_status = 'verified' THEN 1 ELSE 0 END)
                    AS verified
            FROM videos
            """
        ).fetchone()

        datasets = conn.execute(
            """
            SELECT d.dataset_name, COUNT(v.video_id) AS video_count
            FROM datasets d
            LEFT JOIN videos v ON v.dataset_id = d.dataset_id
            WHERE d.source_type = 'local'
            GROUP BY d.dataset_id
            ORDER BY d.dataset_name
            """
        ).fetchall()

    print(f"Total local videos: {totals['total']}")
    print(f"Registered storage: {totals['bytes'] / (1024**3):.2f} GB")
    print(f"Verified glosses: {totals['verified'] or 0}")

    print("\nVideos by dataset:")
    for row in datasets:
        print(f"  {row['dataset_name']}: {row['video_count']}")


def main():
    parser = argparse.ArgumentParser(
        description="ISL local video catalogue manager"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init", help="Initialize the SQLite database")

    scan_parser = commands.add_parser(
        "scan", help="Scan local video folders"
    )
    scan_parser.add_argument("folder", help="Folder containing videos")

    search_parser = commands.add_parser(
        "search", help="Search videos by gloss or filename"
    )
    search_parser.add_argument("query")

    commands.add_parser("stats", help="Show catalogue statistics")

    args = parser.parse_args()

    if args.command == "init":
        initialize_database()
    elif args.command == "scan":
        scan_local_videos(args.folder)
    elif args.command == "search":
        search_videos(args.query)
    elif args.command == "stats":
        show_stats()


if __name__ == "__main__":
    main()


def get_drive_video_records(extensions=None):
    """
    Retrieve Google Drive video metadata from SQLite.
    Does not download videos.
    """

    allowed_extensions = (
        {ext.lower() for ext in extensions}
        if extensions is not None else None
    )

    with connect() as conn:
        rows = conn.execute(
            """
            SELECT
                v.video_id,
                v.filename,
                v.relative_path,
                v.drive_file_id,
                v.drive_path,
                v.gloss,
                v.gloss_status,
                v.file_extension,
                v.file_size_bytes,
                v.modified_time,
                v.download_status,
                d.dataset_name
            FROM videos v
            JOIN datasets d ON d.dataset_id = v.dataset_id
            WHERE d.source_type = 'google_drive'
              AND v.drive_file_id IS NOT NULL
            ORDER BY d.dataset_name, v.filename
            """
        ).fetchall()

    records = []

    for row in rows:
        record = dict(row)

        extension = (record.get("file_extension") or "").lower()

        if allowed_extensions and extension not in allowed_extensions:
            continue

        records.append(record)

    return records
