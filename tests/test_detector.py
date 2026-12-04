"""Tests for Module 3: YOLO11n Object Detection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from detection import detector


def _make_sample_video(path: Path, frames: int = 6, width: int = 320, height: int = 240) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        cv2.putText(frame, f"Frame {i}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
        writer.write(frame)
    writer.release()
    return path


def test_model_loads_with_expected_classes() -> None:
    assert config.MODEL_PATH.exists(), f"Missing YOLO11n weights at {config.MODEL_PATH}"
    model, device = detector.get_yolo_model()
    assert device in {"cpu", "cuda:0"}
    for cls_id, cls_name in config.TARGET_CLASSES.items():
        assert model.names[cls_id] == cls_name


def test_process_video_returns_structured_output(tmp_path: Path) -> None:
    video_path = _make_sample_video(tmp_path / "cam1.mp4", frames=6)
    out_dir = tmp_path / "annotated"
    res_dir = tmp_path / "detections"

    res = detector.process_video(
        video_path=video_path,
        camera_id="Camera_1",
        frame_stride=2,
        save_annotated=True,
        output_dir=out_dir,
        save_results=True,
        results_dir=res_dir,
        restricted_zone=config.CAMERAS["Camera_1"].default_restricted_zone,
    )

    # Required structured keys
    for key in ("camera_id", "people_count", "vehicle_count", "processing_time", "fps"):
        assert key in res

    assert res["camera_id"] == "Camera_1"
    assert res["frames_total"] == 6
    assert res["frames_processed"] == 3
    assert res["processing_time"] > 0
    assert res["fps"] > 0
    assert res["status"] == "Completed"
    assert Path(res["annotated_video_path"]).exists()
    assert Path(res["preview_image_path"]).exists()

    loaded = detector.load_latest_detection("Camera_1", results_dir=res_dir)
    assert loaded is not None
    assert loaded["camera_id"] == "Camera_1"
    assert loaded["frames_processed"] == 3


def test_process_video_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        detector.process_video(tmp_path / "missing.mp4", "Camera_1", save_results=False)
