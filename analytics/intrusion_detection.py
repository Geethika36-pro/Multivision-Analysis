"""Module 5 (Part 2): Restricted-Zone Polygon Intrusion Detection.

Evaluates detected person bounding boxes against configured camera polygons
and generates timestamped restricted-zone intrusion alerts.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import config


def load_alert_config(config_path: str | Path = config.ALERT_CONFIG_PATH) -> Dict[str, Any]:
    """Load persisted crowd thresholds and restricted-zone polygons per camera."""
    defaults: Dict[str, Any] = {}
    for cid, cam in config.CAMERAS.items():
        defaults[cid] = {
            "crowd_threshold": cam.default_crowd_threshold,
            "restricted_zone": [list(pt) for pt in cam.default_restricted_zone],
            "zone_normalized": cam.zone_normalized,
            "zone_enabled": True,
        }

    path = Path(config_path)
    if not path.exists():
        return defaults

    try:
        with path.open("r", encoding="utf-8") as f:
            saved = json.load(f)
        if not isinstance(saved, dict):
            return defaults
        for cid in defaults:
            if cid in saved and isinstance(saved[cid], dict):
                defaults[cid].update(saved[cid])
    except (json.JSONDecodeError, OSError):
        pass
    return defaults


def save_alert_config(
    alert_cfg: Dict[str, Any],
    config_path: str | Path = config.ALERT_CONFIG_PATH,
) -> Path:
    """Persist updated crowd thresholds and restricted-zone polygons."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(alert_cfg, f, indent=2)
    tmp.replace(path)
    return path


def _resolve_polygon_pixels(
    polygon: Sequence[Sequence[float]],
    width: int,
    height: int,
    normalized: bool,
) -> np.ndarray:
    pts: List[List[float]] = []
    for x, y in polygon:
        px = float(x) * max(width, 1) if normalized else float(x)
        py = float(y) * max(height, 1) if normalized else float(y)
        pts.append([px, py])
    return np.array(pts, dtype=np.float32)


def _segments_intersect(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
) -> bool:
    def ccw(p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    d1 = ccw(a1, a2, b1)
    d2 = ccw(a1, a2, b2)
    d3 = ccw(b1, b2, a1)
    d4 = ccw(b1, b2, a2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    return False


def bbox_enters_polygon(
    bbox_xyxy: Sequence[float],
    polygon: Sequence[Sequence[float]],
    frame_width: int = 1,
    frame_height: int = 1,
    zone_normalized: bool = False,
) -> bool:
    """Return True if any part of a bounding box enters or intersects a polygon."""
    if len(polygon) < 3 or len(bbox_xyxy) != 4:
        return False

    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    if x2 <= x1 or y2 <= y1:
        return False

    poly_np = _resolve_polygon_pixels(polygon, frame_width, frame_height, zone_normalized)
    poly_cv = poly_np.reshape((-1, 1, 2))

    # 1. Check key points of the person bounding box (footpoint, center, corners)
    test_points = [
        ((x1 + x2) / 2.0, y2),          # bottom-center (feet)
        ((x1 + x2) / 2.0, (y1 + y2) / 2.0),  # center
        (x1, y1),
        (x2, y1),
        (x2, y2),
        (x1, y2),
    ]
    for pt in test_points:
        if cv2.pointPolygonTest(poly_cv, pt, False) >= 0:
            return True

    # 2. Check if any polygon vertex falls inside the bounding box
    poly_pts = [(float(p[0]), float(p[1])) for p in poly_np]
    for px, py in poly_pts:
        if x1 <= px <= x2 and y1 <= py <= y2:
            return True

    # 3. Check if any polygon edge intersects any bounding-box edge
    box_edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    n = len(poly_pts)
    for i in range(n):
        p_a = poly_pts[i]
        p_b = poly_pts[(i + 1) % n]
        for b_a, b_b in box_edges:
            if _segments_intersect(p_a, p_b, b_a, b_b):
                return True

    return False


def check_restricted_zone_intrusion(
    detection_result: Dict[str, Any],
    polygon: Optional[Sequence[Sequence[float]]] = None,
    zone_normalized: Optional[bool] = None,
    config_path: str | Path = config.ALERT_CONFIG_PATH,
) -> List[Dict[str, Any]]:
    """Inspect a camera detection result for person entries into the restricted polygon."""
    cam_id = config.normalize_camera_id(detection_result["camera_id"])
    cfg = load_alert_config(config_path=config_path).get(cam_id, {})

    if polygon is None:
        if not cfg.get("zone_enabled", True):
            return []
        polygon = cfg.get("restricted_zone") or config.CAMERAS[cam_id].default_restricted_zone

    if not polygon or len(polygon) < 3:
        return []

    if zone_normalized is None:
        zone_normalized = bool(cfg.get("zone_normalized", True))

    width = int(detection_result.get("video_width") or 1)
    height = int(detection_result.get("video_height") or 1)
    frame_detections = detection_result.get("frame_detections", [])

    alerts: List[Dict[str, Any]] = []
    # Report intrusion events (de-duplicated across consecutive frames into distinct episodes,
    # or first frame + peak frame summary so logs stay actionable without flooding).
    intrusion_frames: List[Dict[str, Any]] = []
    for frame_entry in frame_detections:
        frame_idx = int(frame_entry.get("frame_index", 0))
        vid_ts = float(frame_entry.get("timestamp_sec", 0.0))
        for box in frame_entry.get("boxes", []):
            if box.get("class_name") != "person":
                continue
            if bbox_enters_polygon(
                box["bbox_xyxy"],
                polygon=polygon,
                frame_width=width,
                frame_height=height,
                zone_normalized=zone_normalized,
            ):
                intrusion_frames.append(
                    {
                        "frame_index": frame_idx,
                        "video_timestamp_sec": vid_ts,
                        "confidence": box.get("confidence", 0.0),
                        "bbox_xyxy": box["bbox_xyxy"],
                    }
                )
                break  # At most one intrusion event record per frame

    if intrusion_frames:
        first = intrusion_frames[0]
        now_iso = datetime.now(timezone.utc).isoformat()
        alerts.append(
            {
                "camera_id": cam_id,
                "display_name": config.CAMERAS[cam_id].display_name,
                "alert_type": "RESTRICTED ZONE INTRUSION ALERT",
                "severity": "CRITICAL",
                "timestamp": now_iso,
                "video_timestamp_sec": first["video_timestamp_sec"],
                "frame_index": first["frame_index"],
                "intrusion_frame_count": len(intrusion_frames),
                "confidence": first["confidence"],
                "bbox_xyxy": first["bbox_xyxy"],
                "message": (
                    f"{cam_id}: Person entered restricted zone at "
                    f"t={first['video_timestamp_sec']:.2f}s "
                    f"(detected in {len(intrusion_frames)} frame(s))."
                ),
            }
        )

    return alerts
