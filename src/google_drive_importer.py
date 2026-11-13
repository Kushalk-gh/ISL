
import argparse
import json
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "database" / "isl_catalog.db"

INVENTORY_PATH = (
    PROJECT_ROOT / "output" / "drive_inventory_enriched.json"
)


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def filename_to_gloss(filename):
    stem = Path(filename).stem.upper()
    stem = re.sub(r"[^A-Z0-9]+", "_", stem)
    return stem.strip("_") or None


def parse_modified_time(value):
    if not value:
        return None

    try:
        timestamp = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )
        return timestamp.timestamp()
    except (ValueError, TypeError):
        return None


def validate_inventory(data):
    required_top_level = {
        "root_folder_id",
        "folders",
        "videos",
    }

    missing = required_top_level - data.keys()

    if missing:
        raise ValueError(
            f"Inventory is missing fields: {sorted(missing)}"
        )

    if not isinstance(data["folders"], list):
        raise ValueError("Inventory folders must be a list.")

    if not isinstance(data["videos"], list):
        raise ValueError("Inventory videos must be a list.")

    root_id = data["root_folder_id"]

    if not root_id:
        raise ValueError("Root folder ID is missing.")

    folder_ids = {root_id}
    folder_paths = {"ROOT": root_id}

    for folder in data["folders"]:
        folder_id = folder.get("id")
        folder_path = folder.get("path")

        if not folder_id or not folder_path:
            raise ValueError(
                "A folder is missing its ID or path."
            )

        if folder_id in folder_ids:
            raise ValueError(
                f"Duplicate folder ID: {folder_id}"
            )

        if folder_path in folder_paths:
            raise ValueError(
                f"Duplicate folder path: {folder_path}"
            )

        folder_ids.add(folder_id)
        folder_paths[folder_path] = folder_id

    seen_file_ids = set()

    for video in data["videos"]:
        required = [
            "id",
            "name",
            "mimeType",
            "size",
            "modifiedTime",
            "parent_folder_id",
            "drive_path",
        ]

        missing_fields = [
            field for field in required
            if video.get(field) in (None, "")
        ]

        if missing_fields:
            raise ValueError(
                f"Video metadata missing fields: {missing_fields}"
            )

        if video["id"] in seen_file_ids:
            raise ValueError(
                f"Duplicate Drive file ID: {video['id']}"
            )

        seen_file_ids.add(video["id"])

        if video["parent_folder_id"] not in folder_ids:
            raise ValueError(
                f"Unmapped parent folder for: {video['name']}"
            )

        try:
            if int(video["size"]) < 0:
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid video size: {video['name']}"
            )

    return folder_ids, folder_paths


def ensure_schema(conn):
    columns = {
        row["name"]
        for row in conn.execute(
            "PRAGMA table_info(videos)"
        )
    }

    if "drive_path" not in columns:
        conn.execute(
            "ALTER TABLE videos ADD COLUMN drive_path TEXT"
        )


def create_drive_datasets(conn, data):
    dataset_map = {}

    root_id = data["root_folder_id"]

    conn.execute(
        """
        INSERT INTO datasets (
            dataset_name,
            source_type,
            drive_folder_id,
            description
        )
        VALUES (?, 'google_drive', ?, ?)
        ON CONFLICT(dataset_name, source_type)
        DO UPDATE SET
            drive_folder_id = excluded.drive_folder_id,
            updated_at = CURRENT_TIMESTAMP
        """,
        (
            "ROOT",
            root_id,
            "Google Drive root dataset",
        ),
    )

    row = conn.execute(
        """
        SELECT dataset_id
        FROM datasets
        WHERE dataset_name = 'ROOT'
          AND source_type = 'google_drive'
        """
    ).fetchone()

    dataset_map[root_id] = row["dataset_id"]

    for folder in data["folders"]:
        conn.execute(
            """
            INSERT INTO datasets (
                dataset_name,
                source_type,
                drive_folder_id
            )
            VALUES (?, 'google_drive', ?)
            ON CONFLICT(dataset_name, source_type)
            DO UPDATE SET
                drive_folder_id = excluded.drive_folder_id,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                folder["path"],
                folder["id"],
            ),
        )

        row = conn.execute(
            """
            SELECT dataset_id
            FROM datasets
            WHERE dataset_name = ?
              AND source_type = 'google_drive'
            """,
            (folder["path"],),
        ).fetchone()

        dataset_map[folder["id"]] = row["dataset_id"]

    return dataset_map


def build_relative_paths(videos):
    counts = Counter(
        (
            video["parent_folder_id"],
            video["name"],
        )
        for video in videos
    )

    paths = {}

    for video in videos:
        filename = video["name"]
        parent_id = video["parent_folder_id"]

        if counts[(parent_id, filename)] > 1:
            path = Path(filename)

            relative_path = (
                f"{path.stem}__drive_{video['id']}"
                f"{path.suffix}"
            )
        else:
            relative_path = filename

        paths[video["id"]] = relative_path

    return paths


def import_drive_inventory(
    inventory_path=INVENTORY_PATH,
    dry_run=False,
):
    inventory_path = Path(inventory_path)

    if not inventory_path.is_file():
        raise FileNotFoundError(
            f"Inventory not found: {inventory_path}"
        )

    data = json.loads(
        inventory_path.read_text(encoding="utf-8")
    )

    validate_inventory(data)

    videos = data["videos"]

    relative_paths = build_relative_paths(videos)

    stats = {
        "new_videos": 0,
        "updated_videos": 0,
        "unchanged_videos": 0,
        "new_datasets": 0,
        "duplicate_names": 0,
    }

    conn = connect()

    try:
        ensure_schema(conn)

        existing_dataset_count = conn.execute(
            """
            SELECT COUNT(*)
            FROM datasets
            WHERE source_type = 'google_drive'
            """
        ).fetchone()[0]

        dataset_map = create_drive_datasets(
            conn, data
        )

        stats["new_datasets"] = (
            len(dataset_map) - existing_dataset_count
        )

        for video in videos:
            dataset_id = dataset_map[
                video["parent_folder_id"]
            ]

            relative_path = relative_paths[
                video["id"]
            ]

            extension = (
                Path(video["name"]).suffix.lower()
                or None
            )

            size = int(video["size"])
            modified_time = parse_modified_time(
                video["modifiedTime"]
            )

            existing = conn.execute(
                """
                SELECT *
                FROM videos
                WHERE drive_file_id = ?
                """,
                (video["id"],),
            ).fetchone()

            values = (
                dataset_id,
                video["name"],
                relative_path,
                video["id"],
                video["drive_path"],
                filename_to_gloss(video["name"]),
                extension,
                size,
                modified_time,
            )

            if existing:
                unchanged = (
                    existing["dataset_id"] == dataset_id
                    and existing["filename"] == video["name"]
                    and existing["relative_path"] == relative_path
                    and existing["drive_path"] == video["drive_path"]
                    and existing["file_size_bytes"] == size
                    and existing["modified_time"] == modified_time
                )

                if unchanged:
                    stats["unchanged_videos"] += 1
                    continue

                conn.execute(
                    """
                    UPDATE videos SET
                        dataset_id = ?,
                        filename = ?,
                        relative_path = ?,
                        drive_path = ?,
                        gloss = CASE
                            WHEN gloss_status = 'verified'
                            THEN gloss
                            ELSE ?
                        END,
                        file_extension = ?,
                        file_size_bytes = ?,
                        modified_time = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE drive_file_id = ?
                    """,
                    (
                        dataset_id,
                        video["name"],
                        relative_path,
                        video["drive_path"],
                        filename_to_gloss(video["name"]),
                        extension,
                        size,
                        modified_time,
                        video["id"],
                    ),
                )

                stats["updated_videos"] += 1

            else:
                conn.execute(
                    """
                    INSERT INTO videos (
                        dataset_id,
                        filename,
                        relative_path,
                        local_path,
                        drive_file_id,
                        drive_path,
                        gloss,
                        file_extension,
                        file_size_bytes,
                        modified_time,
                        download_status
                    )
                    VALUES (
                        ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, 'pending'
                    )
                    """,
                    values,
                )

                stats["new_videos"] += 1

        stats["duplicate_names"] = sum(
            count > 1
            for count in Counter(
                (
                    v["parent_folder_id"],
                    v["name"],
                )
                for v in videos
            ).values()
        )

        if dry_run:
            conn.rollback()
        else:
            conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()

    print("\nGoogle Drive metadata import report")
    print("-----------------------------------")
    print(f"Inventory videos: {len(videos)}")
    print(f"New datasets: {stats['new_datasets']}")
    print(f"New videos: {stats['new_videos']}")
    print(f"Updated videos: {stats['updated_videos']}")
    print(f"Unchanged videos: {stats['unchanged_videos']}")
    print(f"Duplicate filename groups: {stats['duplicate_names']}")
    print(f"Dry run: {dry_run}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Import Google Drive video metadata into SQLite."
    )

    parser.add_argument(
        "--inventory",
        type=Path,
        default=INVENTORY_PATH,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and simulate import without saving changes.",
    )

    args = parser.parse_args()

    import_drive_inventory(
        inventory_path=args.inventory,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
