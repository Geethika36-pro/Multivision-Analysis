"""Module 1: Video Source Management for MultiVision.

Handles validation, metadata extraction, local selection, folder storage, and
camera assignment tracking across Camera_1 through Camera_4.
"""

from __future__ import annotations

import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import cv2

import config


class VideoValidationError(ValueError):
    """Raised when a video file fails format or OpenCV readability validation."""


def is_supported_extension(filename: str) -> bool:
    """Return True if the file extension is in config.SUPPORTED_VIDEO_EXTENSIONS."""
    return Path(filename).suffix.lower() in config.SUPPORTED_VIDEO_EXTENSIONS


def extract_video_metadata(video_path: str | Path) -> Dict[str, Any]:
    """Validate a video file with OpenCV and extract technical metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        VideoValidationError: If extension is unsupported, file is empty, or
            OpenCV cannot decode at least one frame.
    """
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    if not is_supported_extension(path.name):
        raise VideoValidationError(
            f"Unsupported video format '{path.suffix}'. "
            f"Supported: {sorted(config.SUPPORTED_VIDEO_EXTENSIONS)}"
        )

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise VideoValidationError(f"Video file is empty (0 bytes): {path.name}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoValidationError(f"OpenCV could not open video file: {path.name}")

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ret, frame = cap.read()
        if not ret or frame is None:
            raise VideoValidationError(
                f"Video stream contains no readable frames: {path.name}"
            )

        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]

        # Fallback frame count if container metadata omits it.
        if frame_count <= 0:
            counted = 1
            while True:
                ok, _ = cap.read()
                if not ok:
                    break
                counted += 1
            frame_count = counted

        duration_sec = round(frame_count / fps, 2) if fps > 0 else 0.0
    finally:
        cap.release()

    return {
        "filename": path.name,
        "file_path": str(path.resolve()),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "frame_count": frame_count,
        "fps": round(fps, 2),
        "duration_sec": duration_sec,
        "width": width,
        "height": height,
        "resolution": f"{width}x{height}",
    }


_REGISTRY_LOCK = threading.Lock()


def _load_registry() -> Dict[str, Dict[str, Any]]:
    if not config.VIDEO_REGISTRY_PATH.exists():
        return {}
    try:
        with config.VIDEO_REGISTRY_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_registry(registry: Dict[str, Dict[str, Any]]) -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = config.VIDEO_REGISTRY_PATH.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    tmp_path.replace(config.VIDEO_REGISTRY_PATH)


def clear_camera_folder(
    camera_id: str,
    keep_filenames: Optional[Set[str]] = None,
) -> None:
    """Remove older video files from a camera folder when assigning a new active clip."""
    cam_dir = config.get_camera_video_dir(camera_id)
    keep = keep_filenames or set()
    for item in cam_dir.iterdir():
        if item.is_file() and item.name not in keep and not item.name.startswith(".uploading_"):
            item.unlink()


def register_camera_video(
    camera_id: str,
    stored_path: str | Path,
    source_mode: str = "local",
    upload_status: str = "Ready",
) -> Dict[str, Any]:
    """Validate a stored video file and record its metadata in the camera registry."""
    canonical = config.normalize_camera_id(camera_id)
    meta = extract_video_metadata(stored_path)
    record = {
        "camera_id": canonical,
        "display_name": config.CAMERAS[canonical].display_name,
        "location": config.CAMERAS[canonical].location,
        "source_mode": source_mode,
        "upload_status": upload_status,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        **meta,
    }
    with _REGISTRY_LOCK:
        registry = _load_registry()
        registry[canonical] = record
        _save_registry(registry)
    return record


def assign_local_video(
    source_path: str | Path,
    camera_id: str,
    replace_existing: bool = True,
) -> Dict[str, Any]:
    """Validate a local video file and copy it into the camera's folder."""
    canonical = config.normalize_camera_id(camera_id)
    src = Path(source_path)
    # Validate before copying so corrupt files never enter camera folders.
    extract_video_metadata(src)

    dest_dir = config.get_camera_video_dir(canonical)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / src.name

    if replace_existing:
        clear_camera_folder(canonical, keep_filenames={src.name})

    if src.resolve() != dest_path.resolve():
        shutil.copy2(src, dest_path)

    return register_camera_video(
        canonical,
        dest_path,
        source_mode="local",
        upload_status="Uploaded (Local)",
    )


def save_uploaded_bytes(
    filename: str,
    file_stream: Any,
    camera_id: str,
    replace_existing: bool = True,
) -> Dict[str, Any]:
    """Persist an uploaded file stream for a camera after validating its contents."""
    canonical = config.normalize_camera_id(camera_id)
    safe_name = Path(filename).name
    if not safe_name or not is_supported_extension(safe_name):
        raise VideoValidationError(
            f"Unsupported video filename '{filename}'. "
            f"Allowed extensions: {sorted(config.SUPPORTED_VIDEO_EXTENSIONS)}"
        )

    dest_dir = config.get_camera_video_dir(canonical)
    dest_dir.mkdir(parents=True, exist_ok=True)
    temp_path = dest_dir / f".uploading_{safe_name}"
    final_path = dest_dir / safe_name

    try:
        if hasattr(file_stream, "save"):
            file_stream.save(str(temp_path))
        elif isinstance(file_stream, (bytes, bytearray)):
            temp_path.write_bytes(file_stream)
        else:
            with temp_path.open("wb") as out_f:
                shutil.copyfileobj(file_stream, out_f)

        # Validate the newly written file before promoting it.
        extract_video_metadata(temp_path)
        if replace_existing:
            clear_camera_folder(canonical, keep_filenames={safe_name, temp_path.name})
        temp_path.replace(final_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    return register_camera_video(
        canonical,
        final_path,
        source_mode="network",
        upload_status="Uploaded (Network)",
    )


def get_camera_video_info(camera_id: str) -> Dict[str, Any]:
    """Return current video metadata for a camera, discovering manual folder drops."""
    canonical = config.normalize_camera_id(camera_id)
    cam_cfg = config.CAMERAS[canonical]
    cam_dir = config.get_camera_video_dir(canonical)
    registry = _load_registry()

    entry = registry.get(canonical)
    if entry and Path(entry.get("file_path", "")).exists():
        return entry

    # Fallback: scan camera directory for any supported video placed manually.
    if cam_dir.exists():
        candidates = sorted(
            [
                p
                for p in cam_dir.iterdir()
                if p.is_file() and not p.name.startswith(".") and is_supported_extension(p.name)
            ],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for candidate in candidates:
            try:
                return register_camera_video(
                    canonical,
                    candidate,
                    source_mode="local",
                    upload_status="Detected in Folder",
                )
            except VideoValidationError:
                continue

    return {
        "camera_id": canonical,
        "display_name": cam_cfg.display_name,
        "location": cam_cfg.location,
        "filename": None,
        "file_path": None,
        "size_bytes": 0,
        "size_mb": 0.0,
        "frame_count": 0,
        "fps": 0.0,
        "duration_sec": 0.0,
        "width": 0,
        "height": 0,
        "resolution": "N/A",
        "source_mode": None,
        "upload_status": "Missing",
        "uploaded_at": None,
    }


def get_all_camera_videos() -> List[Dict[str, Any]]:
    """Return video status and metadata for all configured cameras in order."""
    return [get_camera_video_info(cid) for cid in config.CAMERA_IDS]


def get_ready_video_paths() -> Dict[str, str]:
    """Return a mapping of camera_id -> file_path for all cameras with valid videos."""
    ready: Dict[str, str] = {}
    for info in get_all_camera_videos():
        if info.get("file_path") and Path(info["file_path"]).exists():
            ready[info["camera_id"]] = info["file_path"]
    return ready
