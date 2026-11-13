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
        rows = conn.execute(
            """
            SELECT dataset_id, dataset_name, local_folder_path
            FROM datasets
            WHERE source_type = 'local'
              AND local_folder_path IS NOT NULL
            """
        ).fetchall()

        known_folders = []

        for row in rows:
            dataset_folder = Path(
                row["local_folder_path"]
            ).expanduser().resolve()

            if dataset_folder.is_dir():
                known_folders.append({
                    "dataset_id": row["dataset_id"],
                    "dataset_name": row["dataset_name"],
                    "folder": dataset_folder,
                })

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue

            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            try:
                path = path.resolve()
                stat = path.stat()

                metadata = read_video_metadata(path)
                gloss = filename_to_gloss(path.name)

                # STEP 1: Find an existing local record by exact path.
                matches = conn.execute(
                    """
                    SELECT v.video_id
                    FROM videos v
                    JOIN datasets d ON d.dataset_id = v.dataset_id
                    WHERE d.source_type = 'local'
                      AND v.local_path = ?
                    """,
                    (str(path),)
                ).fetchall()

                if len(matches) > 1:
                    skipped += 1
                    print(
                        f"Skipped duplicate catalogue path: {path}"
                    )
                    continue

                if matches:
                    # Update the existing record without changing
                    # its ID, dataset assignment or relative path.
                    conn.execute(
                        """
                        UPDATE videos SET
                            filename = ?,
                            gloss = CASE
                                WHEN gloss_status = 'verified'
                                THEN gloss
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
                            path.name,
                            gloss,
                            path.suffix.lower(),
                            stat.st_size,
                            stat.st_mtime,
                            metadata["duration_seconds"],
                            metadata["fps"],
                            metadata["width"],
                            metadata["height"],
                            matches[0]["video_id"],
                        )
                    )

                    updated += 1
                    continue

                # STEP 2: Identify the dataset for a genuinely new file.
                folder_matches = [
                    item for item in known_folders
                    if item["folder"] in path.parents
                ]

                if folder_matches:
                    dataset_info = max(
                        folder_matches,
                        key=lambda item: len(item["folder"].parts)
                    )

                    dataset_id = dataset_info["dataset_id"]
                    dataset_folder = dataset_info["folder"]

                else:
                    # Infer the dataset folder for a new dataset.
                    relative_to_root = path.relative_to(root)
                    parts = relative_to_root.parts

                    if not parts:
                        skipped += 1
                        continue

                    if parts[0] == "drive_videos" and len(parts) > 2:
                        dataset_name = parts[1]
                        dataset_folder = (
                            root / "drive_videos" / dataset_name
                        )
                    elif len(parts) > 1:
                        dataset_name = parts[0]
                        dataset_folder = root / parts[0]
                    else:
                        dataset_name = root.name
                        dataset_folder = root

                    conn.execute(
                        """
                        INSERT INTO datasets (
                            dataset_name,
                            source_type,
                            local_folder_path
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
                        SELECT dataset_id
                        FROM datasets
                        WHERE dataset_name = ?
                          AND source_type = 'local'
                        """,
                        (dataset_name,)
                    ).fetchone()

                    dataset_id = dataset["dataset_id"]
                    dataset_folder = dataset_folder.resolve()

                    known_folders.append({
                        "dataset_id": dataset_id,
                        "dataset_name": dataset_name,
                        "folder": dataset_folder,
                    })

                # IMPORTANT:
                # Preserve the existing catalogue convention.
                # Relative paths are measured from the dataset
                # folder's parent, not from the dataset folder.
                relative_path = path.relative_to(
                    dataset_folder.parent
                ).as_posix()

                # STEP 3: Check the dataset-relative path too.
                existing = conn.execute(
                    """
                    SELECT video_id
                    FROM videos
                    WHERE dataset_id = ?
                      AND relative_path = ?
                    """,
                    (dataset_id, relative_path)
                ).fetchone()

                values = (
                    path.name,
                    str(path),
                    gloss,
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
                                WHEN gloss_status = 'verified'
                                THEN gloss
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
                        values + (existing["video_id"],)
                    )
                    updated += 1

                else:
                    conn.execute(
                        """
                        INSERT INTO videos (
                            dataset_id,
                            filename,
                            relative_path,
                            local_path,
                            gloss,
                            file_extension,
                            file_size_bytes,
                            modified_time,
                            duration_seconds,
                            fps,
                            width,
                            height
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            dataset_id,
                            path.name,
                            relative_path,
                            str(path),
                            gloss,
                            path.suffix.lower(),
                            stat.st_size,
                            stat.st_mtime,
                            metadata["duration_seconds"],
                            metadata["fps"],
                            metadata["width"],
                            metadata["height"],
                        )
                    )
                    discovered += 1

            except (OSError, sqlite3.Error, ValueError) as exc:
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
                SUM(
                    CASE WHEN gloss_status = 'verified'
                    THEN 1 ELSE 0 END
                ) AS verified
            FROM videos v
            JOIN datasets d ON d.dataset_id = v.dataset_id
            WHERE d.source_type = 'local'
              AND v.local_path IS NOT NULL
            """
        ).fetchone()

        drive_total = conn.execute(
            """
            SELECT COUNT(*) AS total
            FROM videos v
            JOIN datasets d ON d.dataset_id = v.dataset_id
            WHERE d.source_type = 'google_drive'
            """
        ).fetchone()["total"]

        datasets = conn.execute(
            """
            SELECT
                d.dataset_name,
                COUNT(v.video_id) AS video_count
            FROM datasets d
            LEFT JOIN videos v
                ON v.dataset_id = d.dataset_id
                AND v.local_path IS NOT NULL
            WHERE d.source_type = 'local'
            GROUP BY d.dataset_id
            HAVING COUNT(v.video_id) > 0
            ORDER BY d.dataset_name
            """
        ).fetchall()

    print(f"Total local videos: {totals['total']}")
    print(f"Google Drive metadata records: {drive_total}")
    print(f"Registered local storage: {totals['bytes'] / (1024**3):.2f} GB")
    print(f"Verified local glosses: {totals['verified'] or 0}")

    print("\nLocal videos by dataset:")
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
