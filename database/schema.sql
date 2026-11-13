PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'local'
        CHECK(source_type IN ('local', 'google_drive')),
    drive_folder_id TEXT,
    local_folder_path TEXT,
    description TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(dataset_name, source_type)
);

CREATE TABLE IF NOT EXISTS videos (
    video_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL,
    filename TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    local_path TEXT,
    drive_file_id TEXT,
    drive_path TEXT,
    gloss TEXT,
    gloss_status TEXT NOT NULL DEFAULT 'needs_review'
        CHECK(gloss_status IN ('needs_review', 'verified')),
    file_extension TEXT,
    file_size_bytes INTEGER,
    modified_time REAL,
    duration_seconds REAL,
    fps REAL,
    width INTEGER,
    height INTEGER,
    checksum_sha256 TEXT,
    download_status TEXT NOT NULL DEFAULT 'not_applicable'
        CHECK(download_status IN (
            'not_applicable', 'pending', 'downloading',
            'downloaded', 'failed'
        )),
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(dataset_id) REFERENCES datasets(dataset_id),
    UNIQUE(dataset_id, relative_path)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_videos_drive_file
ON videos(drive_file_id)
WHERE drive_file_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_videos_gloss
ON videos(gloss);

CREATE INDEX IF NOT EXISTS idx_videos_dataset
ON videos(dataset_id);

CREATE TABLE IF NOT EXISTS gloss_aliases (
    alias_id INTEGER PRIMARY KEY AUTOINCREMENT,
    gloss TEXT NOT NULL,
    alias TEXT NOT NULL,
    verified INTEGER NOT NULL DEFAULT 0
        CHECK(verified IN (0, 1)),
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(gloss, alias)
);

CREATE TABLE IF NOT EXISTS processed_poses (
    pose_id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT,
    processing_config TEXT,
    keypoint_path TEXT NOT NULL,
    validation_status TEXT NOT NULL DEFAULT 'needs_review'
        CHECK(validation_status IN ('needs_review', 'valid', 'invalid')),
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(video_id) REFERENCES videos(video_id),
    UNIQUE(video_id, model_name, model_version, processing_config)
);
