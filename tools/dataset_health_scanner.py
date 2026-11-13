#!/usr/bin/env python3
"""Resumable technical health scan for the ISL video catalogue.

Phase 1 checks inventory, file integrity, FFprobe metadata, and full OpenCV
frame decoding. It does not download Drive files, change catalogue records,
modify source videos, or claim that a clip has the correct ISL meaning.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import cv2
except ImportError:
    cv2 = None

SCANNER_VERSION = "1.2.0"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = PROJECT_ROOT / "database" / "isl_catalog.db"
DEFAULT_DRIVE_CACHE = PROJECT_ROOT / "output" / "drive_cache"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "dataset_health"
CSV_FIELDS = [
    "video_id", "source_type", "dataset_name", "filename", "gloss",
    "gloss_status", "recorded_path", "resolved_path", "technical_status",
    "reason", "file_size_bytes", "mtime_ns", "duration_seconds", "fps",
    "width", "height", "codec", "pixel_format", "field_order",
    "frame_count_probe", "frames_decoded", "decode_failures", "decode_rate",
    "decoder_warning_count", "decoder_warning_types", "decoder_warning_sample",
    "decoder_stderr_bytes", "scan_seconds", "scanner_version", "scanned_at_utc",
]
WARNING_FIELDS = [
    "video_id", "source_type", "dataset_name", "filename", "resolved_path",
    "decoder_warning_count", "decoder_warning_types", "decoder_warning_sample",
    "decoder_stderr_bytes", "scanned_at_utc",
]


def _safe_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
        return result if result == result and abs(result) != float("inf") else None
    except (TypeError, ValueError, OverflowError):
        return None


def load_catalogue(db_path: Path, source_filter: str) -> list[dict[str, Any]]:
    if not db_path.is_file():
        raise FileNotFoundError(f"Catalogue database not found: {db_path}")
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """SELECT v.*, d.dataset_name, d.source_type
               FROM videos AS v
               LEFT JOIN datasets AS d ON d.dataset_id = v.dataset_id
               ORDER BY d.source_type, d.dataset_name, v.filename"""
        ).fetchall()
        records = []
        for row in rows:
            item = dict(row)
            source = (item.get("source_type") or "unknown").lower()
            if source_filter != "all" and source != source_filter:
                continue
            ext = (item.get("file_extension") or Path(item.get("filename") or "").suffix).lower()
            if ext and ext not in VIDEO_EXTENSIONS:
                continue
            records.append(item)
        return records
    finally:
        conn.close()


def resolve_record_path(record: dict[str, Any], drive_cache: Path) -> tuple[Path | None, str]:
    source = (record.get("source_type") or "").lower()
    if source == "local":
        raw = record.get("local_path")
        if raw:
            path = Path(str(raw)).expanduser()
            return (path, str(raw))
        return None, ""
    if source == "google_drive":
        file_id = record.get("drive_file_id")
        filename = record.get("filename") or ""
        if file_id and filename:
            candidate = drive_cache / f"{file_id}_{Path(filename).name}"
            if candidate.is_file():
                return candidate, str(record.get("drive_path") or "")
        return None, str(record.get("drive_path") or "")
    raw = record.get("local_path")
    return (Path(str(raw)).expanduser(), str(raw)) if raw else (None, "")


def probe_video(path: Path, timeout: int = 30) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"probe_status": "UNAVAILABLE"}
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt,field_order,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
        "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return {"probe_status": "TIMEOUT"}
    except OSError as exc:
        return {"probe_status": type(exc).__name__}
    if result.returncode != 0:
        return {"probe_status": "FAILED"}
    try:
        streams = json.loads(result.stdout or "{}").get("streams") or []
        if not streams:
            return {"probe_status": "NO_VIDEO_STREAM"}
        stream = streams[0]
        fps = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
        if isinstance(fps, str) and "/" in fps:
            numerator, denominator = fps.split("/", 1)
            fps = float(numerator) / float(denominator) if float(denominator) else None
        return {
            "probe_status": "PASS", "codec": stream.get("codec_name"),
            "pixel_format": stream.get("pix_fmt"), "field_order": stream.get("field_order"),
            "width": _safe_int(stream.get("width")),
            "height": _safe_int(stream.get("height")),
            "fps": _safe_float(fps), "duration_seconds": _safe_float(stream.get("duration")),
            "frame_count_probe": _safe_int(stream.get("nb_frames")),
        }
    except (ValueError, TypeError, ZeroDivisionError):
        return {"probe_status": "PARSE_ERROR"}


def decode_video(path: Path) -> dict[str, Any]:
    """Decode with OpenCV while capturing native stderr (including FFmpeg logs).

    OpenCV's FFmpeg backend writes swscaler diagnostics directly to file
    descriptor 2, so redirecting Python's sys.stderr alone does not capture
    them. The scanner is sequential, making a temporary fd-level capture safe.
    """
    if cv2 is None:
        return {
            "decode_status": "UNAVAILABLE", "frames_decoded": 0,
            "decode_failures": 0, "decoder_warning_count": 0,
            "decoder_warning_types": "", "decoder_warning_sample": "",
            "decoder_stderr_bytes": 0,
        }

    capture = tempfile.TemporaryFile(mode="w+b")
    saved_stderr = None
    decoded = 0
    failures = 0
    decode_status = "PASS"
    cap = None
    try:
        try:
            sys.stderr.flush()
        except Exception:
            pass
        saved_stderr = os.dup(2)
        os.dup2(capture.fileno(), 2)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            decode_status = "OPEN_FAILED"
        else:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame is None or frame.size == 0:
                    failures += 1
                else:
                    decoded += 1
            if decoded == 0:
                decode_status = "NO_FRAMES"
    except Exception as exc:
        decode_status = type(exc).__name__
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if saved_stderr is not None:
            try:
                os.dup2(saved_stderr, 2)
            finally:
                os.close(saved_stderr)
        capture.flush()
        capture.seek(0)
        raw_stderr = capture.read()
        capture.close()

    stderr_text = raw_stderr.decode("utf-8", errors="replace")
    # Count each swscaler conversion warning once by its distinctive message;
    # retain a compact sample rather than copying long repeated diagnostics.
    warning_matches = re.findall(
        r"Cannot convert interlaced to progressive frames or vice versa\.",
        stderr_text,
        flags=re.IGNORECASE,
    )
    warning_count = len(warning_matches)
    warning_types = "SWSCALER_INTERLACED_CONVERSION" if warning_count else ""
    warning_sample = (
        "Cannot convert interlaced to progressive frames or vice versa."
        if warning_count else ""
    )
    return {
        "decode_status": decode_status,
        "frames_decoded": decoded,
        "decode_failures": failures,
        "decoder_warning_count": warning_count,
        "decoder_warning_types": warning_types,
        "decoder_warning_sample": warning_sample,
        "decoder_stderr_bytes": len(raw_stderr),
    }


def file_signature(path: Path) -> str:
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{SCANNER_VERSION}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_resume(csv_path: Path) -> dict[str, dict[str, str]]:
    if not csv_path.is_file():
        return {}
    done = {}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            signature = row.pop("_signature", None)
            if signature:
                done[signature] = row
    return done


def append_result(csv_path: Path, row: dict[str, Any], signature: str) -> None:
    exists = csv_path.is_file() and csv_path.stat().st_size > 0
    fields = CSV_FIELDS + ["_signature"]
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        payload = {field: row.get(field) for field in CSV_FIELDS}
        payload["_signature"] = signature
        writer.writerow(payload)


def append_warning_result(warnings_path: Path, row: dict[str, Any]) -> None:
    if not row.get("decoder_warning_count"):
        return
    exists = warnings_path.is_file() and warnings_path.stat().st_size > 0
    with warnings_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=WARNING_FIELDS, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({field: row.get(field) for field in WARNING_FIELDS})


def scan_one(record: dict[str, Any], drive_cache: Path) -> tuple[dict[str, Any], str | None]:
    started = time.monotonic()
    path, recorded_path = resolve_record_path(record, drive_cache)
    row: dict[str, Any] = {
        "video_id": record.get("video_id"),
        "source_type": record.get("source_type"),
        "dataset_name": record.get("dataset_name"),
        "filename": record.get("filename"),
        "gloss": record.get("gloss"),
        "gloss_status": record.get("gloss_status"),
        "recorded_path": recorded_path,
        "resolved_path": str(path) if path else "",
        "technical_status": "NOT_TESTED", "reason": "",
        "scanner_version": SCANNER_VERSION,
        "scanned_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if path is None or not path.is_file():
        row.update(technical_status="NOT_DOWNLOADED" if record.get("source_type") == "google_drive" else "MISSING_FILE",
                   reason="No local cached file is available for technical inspection.")
        row["scan_seconds"] = round(time.monotonic() - started, 3)
        return row, None
    try:
        stat = path.stat()
        row["file_size_bytes"] = stat.st_size
        row["mtime_ns"] = stat.st_mtime_ns
        signature = file_signature(path)
    except OSError as exc:
        row.update(technical_status="FAIL", reason=f"FILE_STAT_{type(exc).__name__}")
        row["scan_seconds"] = round(time.monotonic() - started, 3)
        return row, None
    if stat.st_size <= 0:
        row.update(technical_status="FAIL", reason="EMPTY_FILE")
        row["scan_seconds"] = round(time.monotonic() - started, 3)
        return row, signature
    probe = probe_video(path)
    decoded = decode_video(path)
    for key in ("duration_seconds", "fps", "width", "height", "codec", "pixel_format",
                "field_order", "frame_count_probe"):
        row[key] = probe.get(key)
    row["frames_decoded"] = decoded.get("frames_decoded", 0)
    row["decode_failures"] = decoded.get("decode_failures", 0)
    for key in ("decoder_warning_count", "decoder_warning_types",
                "decoder_warning_sample", "decoder_stderr_bytes"):
        row[key] = decoded.get(key, 0 if key in ("decoder_warning_count", "decoder_stderr_bytes") else "")
    expected = row.get("frame_count_probe")
    actual = row.get("frames_decoded") or 0
    row["decode_rate"] = round(actual / expected, 4) if expected and expected > 0 else None
    reasons = []
    if probe.get("probe_status") != "PASS":
        reasons.append(f"FFPROBE_{probe.get('probe_status')}")
    if decoded.get("decode_status") != "PASS":
        reasons.append(f"DECODE_{decoded.get('decode_status')}")
    if row["decode_failures"] > 0:
        reasons.append("DECODE_FRAME_ERRORS")
    # FFprobe's frame count can differ from OpenCV by a small amount even
    # when the file decodes cleanly (for example, one final frame).
    # Treat a small discrepancy as WARNING, not a hard failure.
    discrepancy_warning = False
    if actual > 0 and expected and actual < expected:
        discrepancy_warning = bool(
            row["decode_failures"] == 0 and row["decode_rate"] is not None
            and row["decode_rate"] >= 0.98
        )
        reasons.append(
            "FRAME_COUNT_SMALL_DISCREPANCY" if discrepancy_warning
            else "DECODED_FRAMES_BELOW_PROBE_COUNT"
        )
    row["technical_status"] = (
        "FAIL" if reasons and not (
            probe.get("probe_status") == "PASS"
            and decoded.get("decode_status") == "PASS"
            and row["decode_failures"] == 0
            and discrepancy_warning
            and len(reasons) == 1
        ) else "WARNING" if discrepancy_warning else "PASS"
    )
    row["reason"] = ";".join(reasons)
    row["scan_seconds"] = round(time.monotonic() - started, 3)
    return row, signature


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--drive-cache", type=Path, default=DEFAULT_DRIVE_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", choices=("all", "local", "google_drive"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="Pilot limit; 0 scans all records")
    parser.add_argument("--no-resume", action="store_true", help="Ignore previous scan results")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or a positive integer")
    if cv2 is None:
        print("ERROR: OpenCV is not installed in the active Python environment.")
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "scan_results.csv"
    jsonl_path = args.output_dir / "scan_results.jsonl"
    warnings_path = args.output_dir / "decoder_warnings.csv"
    if args.no_resume:
        csv_path.unlink(missing_ok=True)
        jsonl_path.unlink(missing_ok=True)
        warnings_path.unlink(missing_ok=True)
    records = load_catalogue(args.db.resolve(), args.source)
    if args.limit:
        records = records[:args.limit]
    previous = {} if args.no_resume else load_resume(csv_path)
    scanned = skipped = 0
    counts: dict[str, int] = {}
    decoder_warning_total = 0
    videos_with_decoder_warnings = 0
    if not warnings_path.exists():
        with warnings_path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=WARNING_FIELDS).writeheader()
    for index, record in enumerate(records, start=1):
        path, _ = resolve_record_path(record, args.drive_cache.resolve())
        signature = None
        if path is not None and path.is_file():
            try:
                signature = file_signature(path)
            except OSError:
                pass
        if signature and signature in previous:
            skipped += 1
            status = previous[signature].get("technical_status", "UNKNOWN")
            counts[status] = counts.get(status, 0) + 1
            prior_warning_count = _safe_int(previous[signature].get("decoder_warning_count")) or 0
            decoder_warning_total += prior_warning_count
            videos_with_decoder_warnings += int(prior_warning_count > 0)
            continue
        row, signature = scan_one(record, args.drive_cache.resolve())
        if signature and not args.no_resume:
            append_result(csv_path, row, signature)
        elif not signature:
            append_result(csv_path, row, "")
        append_warning_result(warnings_path, row)
        with jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        status = str(row.get("technical_status", "UNKNOWN"))
        counts[status] = counts.get(status, 0) + 1
        warning_count = _safe_int(row.get("decoder_warning_count")) or 0
        decoder_warning_total += warning_count
        videos_with_decoder_warnings += int(warning_count > 0)
        scanned += 1
        print(f"[{index}/{len(records)}] {row.get('filename')} -> {status}")
    summary = {
        "scanner_version": SCANNER_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "database": str(args.db.resolve()), "source_filter": args.source,
        "records_in_this_run": len(records), "newly_scanned": scanned,
        "resumed_skips": skipped, "status_counts_this_run": counts,
        "videos_with_decoder_warnings": videos_with_decoder_warnings,
        "decoder_warning_messages_total": decoder_warning_total,
        "note": "Technical file/decode health only; not ISL linguistic verification or RTMPose quality.",
    }
    (args.output_dir / "scan_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nScan run complete")
    print(json.dumps(summary, indent=2))
    print(f"CSV: {csv_path}")
    print(f"JSONL: {jsonl_path}")
    print(f"Decoder warnings CSV: {warnings_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
