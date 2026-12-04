"""Tests for Module 1 (Video Source Management) and Module 2 (Flask Client-Server)."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from werkzeug.serving import make_server

import config
from server.server import create_app
from source import client, video_upload


def _make_test_mp4(path: Path, frames: int = 10, width: int = 320, height: int = 240, fps: float = 10.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to initialize OpenCV VideoWriter"
    for i in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 5, 40), (80 + i * 5, 140), (0, 200, 255), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def isolated_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    videos_dir = tmp_path / "videos"
    results_dir = tmp_path / "results"
    for cam in config.CAMERAS.values():
        (videos_dir / cam.folder_name).mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "VIDEOS_DIR", videos_dir)
    monkeypatch.setattr(config, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(config, "VIDEO_REGISTRY_PATH", results_dir / "video_registry.json")
    return tmp_path


def test_video_validation_accepts_valid_mp4(isolated_storage: Path) -> None:
    sample = _make_test_mp4(isolated_storage / "valid.mp4", frames=12, width=320, height=240, fps=12.0)
    meta = video_upload.extract_video_metadata(sample)
    assert meta["filename"] == "valid.mp4"
    assert meta["width"] == 320
    assert meta["height"] == 240
    assert meta["resolution"] == "320x240"
    assert meta["frame_count"] == 12
    assert meta["duration_sec"] == pytest.approx(1.0, abs=0.2)


def test_video_validation_rejects_invalid_files(isolated_storage: Path) -> None:
    with pytest.raises(FileNotFoundError):
        video_upload.extract_video_metadata(isolated_storage / "does_not_exist.mp4")

    txt_file = isolated_storage / "notes.txt"
    txt_file.write_text("not a video", encoding="utf-8")
    with pytest.raises(video_upload.VideoValidationError):
        video_upload.extract_video_metadata(txt_file)

    empty_mp4 = isolated_storage / "empty.mp4"
    empty_mp4.write_bytes(b"")
    with pytest.raises(video_upload.VideoValidationError):
        video_upload.extract_video_metadata(empty_mp4)

    corrupt_mp4 = isolated_storage / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"not real mp4 header bytes 1234567890")
    with pytest.raises(video_upload.VideoValidationError):
        video_upload.extract_video_metadata(corrupt_mp4)


def test_assign_local_video_stores_in_camera_folder(isolated_storage: Path) -> None:
    sample = _make_test_mp4(isolated_storage / "entrance.mp4")
    record = video_upload.assign_local_video(sample, "Camera_1")
    stored = Path(record["file_path"])
    assert stored.exists()
    assert stored.parent == config.VIDEOS_DIR / "camera_1"
    assert record["upload_status"] == "Uploaded (Local)"

    all_cams = video_upload.get_all_camera_videos()
    assert len(all_cams) == 4
    assert all_cams[0]["filename"] == "entrance.mp4"
    assert all_cams[1]["upload_status"] == "Missing"


def test_flask_endpoints_and_validation(isolated_storage: Path) -> None:
    app = create_app()
    test_client = app.test_client()

    health_resp = test_client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["status"] == "ok"

    sample = _make_test_mp4(isolated_storage / "corridor.mp4")
    with sample.open("rb") as f:
        ok_resp = test_client.post(
            "/upload",
            data={"camera_id": "Camera_2", "video": (f, "corridor.mp4")},
            content_type="multipart/form-data",
        )
    assert ok_resp.status_code == 200
    payload = ok_resp.get_json()
    assert payload["status"] == "success"
    assert payload["camera_id"] == "Camera_2"
    assert Path(payload["metadata"]["file_path"]).parent == config.VIDEOS_DIR / "camera_2"

    # Invalid camera ID
    with sample.open("rb") as f:
        bad_cam = test_client.post(
            "/upload",
            data={"camera_id": "Camera_99", "video": (f, "corridor.mp4")},
            content_type="multipart/form-data",
        )
    assert bad_cam.status_code == 400

    # Corrupt MP4 rejected cleanly
    corrupt = isolated_storage / "bad.mp4"
    corrupt.write_bytes(b"corrupted binary content")
    with corrupt.open("rb") as f:
        bad_vid = test_client.post(
            "/upload",
            data={"camera_id": "Camera_3", "video": (f, "bad.mp4")},
            content_type="multipart/form-data",
        )
    assert bad_vid.status_code == 400


def test_live_flask_client_simulation_and_connection_error(isolated_storage: Path) -> None:
    app = create_app()
    srv = make_server("127.0.0.1", 0, app, threaded=True)
    port = srv.server_port
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()

    try:
        health = client.check_server_health("127.0.0.1", port)
        assert health["reachable"] is True

        cam_map = {}
        for idx, cid in enumerate(config.CAMERA_IDS, start=1):
            p = _make_test_mp4(isolated_storage / f"sim_cam_{idx}.mp4", frames=6)
            cam_map[cid] = p

        outcomes = client.simulate_multi_laptop_upload(cam_map, server_ip="127.0.0.1", port=port, concurrent=True)
        assert len(outcomes) == 4
        assert all(item["success"] for item in outcomes)

        ready = video_upload.get_ready_video_paths()
        assert set(ready.keys()) == set(config.CAMERA_IDS)
    finally:
        srv.shutdown()

    # Connection failure to stopped server should return graceful failure dict
    failed = client.upload_video_to_server(
        isolated_storage / "sim_cam_1.mp4",
        "Camera_1",
        server_ip="127.0.0.1",
        port=port,
        timeout=2.0,
    )
    assert failed["success"] is False
    assert "error" in failed["message"].lower()
