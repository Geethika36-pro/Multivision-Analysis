"""Tests for Module 5: Crowd Monitoring, Restricted-Zone Intrusion, and Tabular Utils."""

from __future__ import annotations

from pathlib import Path

import config
from analytics.crowd_monitor import (
    check_crowd_density,
    evaluate_all_and_record,
    load_alert_history,
)
from analytics.intrusion_detection import (
    bbox_enters_polygon,
    check_restricted_zone_intrusion,
    load_alert_config,
    save_alert_config,
)
from analytics.tabular import to_display_table, write_rows_to_csv


def test_crowd_density_alert_triggered_above_threshold(tmp_path: Path) -> None:
    cfg_path = tmp_path / "alert_config.json"
    save_alert_config({"Camera_1": {"crowd_threshold": 3}}, config_path=cfg_path)

    det_ok = {
        "camera_id": "Camera_1",
        "status": "Completed",
        "people_count": 3,
        "frame_detections": [{"frame_index": 0, "timestamp_sec": 0.0, "people_in_frame": 3, "boxes": []}],
    }
    assert check_crowd_density(det_ok, config_path=cfg_path) == []

    det_high = {
        "camera_id": "Camera_1",
        "status": "Completed",
        "people_count": 5,
        "frame_detections": [{"frame_index": 4, "timestamp_sec": 0.4, "people_in_frame": 5, "boxes": []}],
    }
    alerts = check_crowd_density(det_high, config_path=cfg_path)
    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "HIGH CROWD DENSITY ALERT"
    assert alerts[0]["camera_id"] == "Camera_1"
    assert alerts[0]["people_count"] == 5
    assert alerts[0]["video_timestamp_sec"] == 0.4


def test_bbox_enters_polygon_geometry() -> None:
    # Normalized rectangle [0.5, 0.5] to [0.9, 0.9] on 1000x1000 frame -> [500, 500] to [900, 900]
    poly = [(0.5, 0.5), (0.9, 0.5), (0.9, 0.9), (0.5, 0.9)]
    # Person clearly inside
    assert bbox_enters_polygon([600, 600, 700, 800], poly, 1000, 1000, zone_normalized=True) is True
    # Person clearly outside
    assert bbox_enters_polygon([50, 50, 150, 250], poly, 1000, 1000, zone_normalized=True) is False
    # Person partially crossing polygon edge
    assert bbox_enters_polygon([450, 550, 520, 700], poly, 1000, 1000, zone_normalized=True) is True


def test_restricted_zone_intrusion_and_history_persistence(tmp_path: Path) -> None:
    cfg_path = tmp_path / "alert_config.json"
    alerts_dir = tmp_path / "alerts"
    cfg = load_alert_config(config_path=cfg_path)
    cfg["Camera_3"]["crowd_threshold"] = 2
    cfg["Camera_3"]["restricted_zone"] = [(0.0, 0.5), (0.5, 0.5), (0.5, 1.0), (0.0, 1.0)]
    cfg["Camera_3"]["zone_normalized"] = True
    save_alert_config(cfg, config_path=cfg_path)

    det_res = {
        "camera_id": "Camera_3",
        "status": "Completed",
        "people_count": 4,
        "video_width": 640,
        "video_height": 480,
        "frame_detections": [
            {
                "frame_index": 2,
                "timestamp_sec": 0.2,
                "people_in_frame": 4,
                "boxes": [
                    {
                        "class_name": "person",
                        "confidence": 0.89,
                        "bbox_xyxy": [60.0, 260.0, 140.0, 420.0],
                    }
                ],
            }
        ],
    }

    intrusions = check_restricted_zone_intrusion(det_res, config_path=cfg_path)
    assert len(intrusions) == 1
    assert intrusions[0]["alert_type"] == "RESTRICTED ZONE INTRUSION ALERT"
    assert intrusions[0]["camera_id"] == "Camera_3"

    recorded = evaluate_all_and_record({"Camera_3": det_res}, alerts_dir=alerts_dir, config_path=cfg_path)
    assert len(recorded) == 2
    history = load_alert_history(alerts_dir=alerts_dir)
    assert len(history) == 2


def test_tabular_fallback_display_and_csv(tmp_path: Path) -> None:
    rows = [{"camera_id": "Camera_1", "people_count": 4, "fps": 12.5}]
    table = to_display_table(rows)
    assert table is not None
    csv_path = write_rows_to_csv(rows, tmp_path / "out.csv")
    assert csv_path.exists()
    content = csv_path.read_text(encoding="utf-8")
    assert "Camera_1" in content
