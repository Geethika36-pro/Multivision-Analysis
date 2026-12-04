"""Tests for Module 7: Performance Benchmarking and JSON/CSV Storage."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import config
from performance.benchmark import (
    BENCHMARK_HISTORY_CSV,
    BENCHMARK_HISTORY_JSON,
    BENCHMARK_LATEST_JSON,
    load_benchmark_history,
    load_latest_benchmark,
    run_benchmark,
)


def _make_clip(path: Path, frames: int = 4) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((240, 320, 3), 50 + i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_benchmark_runs_and_persists_json_and_csv(tmp_path: Path) -> None:
    clips = {
        cid: _make_clip(tmp_path / f"{cid}.mp4", frames=4)
        for cid in config.CAMERA_IDS
    }
    bench_dir = tmp_path / "benchmarks"
    det_dir = tmp_path / "detections"
    alerts_dir = tmp_path / "alerts"
    out_dir = tmp_path / "output"
    cfg_path = tmp_path / "alert_config.json"

    res = run_benchmark(
        camera_videos=clips,
        num_workers=2,
        frame_stride=2,
        save_annotated=False,
        device_strategy="cpu",
        output_dir=out_dir,
        results_dir=det_dir,
        alerts_dir=alerts_dir,
        benchmarks_dir=bench_dir,
        alert_config_path=cfg_path,
        repeats=1,
    )

    assert res["cameras_count"] == 4
    assert res["frames_processed"] == 8
    comp = res["comparison"]
    assert comp["sequential_execution_time"] > 0
    assert comp["parallel_execution_time"] > 0
    assert comp["speedup"] > 0
    assert comp["parallel_efficiency_pct"] > 0

    assert (bench_dir / BENCHMARK_LATEST_JSON).exists()
    assert (bench_dir / BENCHMARK_HISTORY_JSON).exists()
    assert (bench_dir / BENCHMARK_HISTORY_CSV).exists()

    loaded_latest = load_latest_benchmark(benchmarks_dir=bench_dir)
    assert loaded_latest is not None
    assert loaded_latest["run_id"] == res["run_id"]

    history = load_benchmark_history(benchmarks_dir=bench_dir)
    assert len(history) == 1
