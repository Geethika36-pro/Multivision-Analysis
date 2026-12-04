"""Tests for sequential processing, multiprocessing engine, and metrics."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from parallel.multiprocessing_engine import inspect_hardware_strategy, run_parallel_processing
from performance.metrics import (
    calculate_fps_improvement,
    calculate_parallel_efficiency,
    calculate_speedup,
    summarize_comparison,
)
from performance.sequential import run_sequential_processing


def _make_clip(path: Path, frames: int = 6) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((240, 320, 3), 40 + i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_performance_metric_formulas() -> None:
    speedup = calculate_speedup(sequential_time=12.0, parallel_time=4.0)
    assert speedup == pytest.approx(3.0)
    efficiency = calculate_parallel_efficiency(speedup=3.0, num_workers=4)
    assert efficiency == pytest.approx(75.0)
    gain = calculate_fps_improvement(sequential_fps=10.0, parallel_fps=30.0)
    assert gain == pytest.approx(200.0)

    comp = summarize_comparison(
        {"total_execution_time": 12.0, "aggregate_fps": 10.0},
        {"total_execution_time": 4.0, "aggregate_fps": 30.0, "worker_count": 4},
    )
    assert comp["speedup"] == pytest.approx(3.0)
    assert comp["parallel_efficiency_pct"] == pytest.approx(75.0)
    assert comp["time_saved_sec"] == pytest.approx(8.0)


def test_hardware_strategy_inspection() -> None:
    hw = inspect_hardware_strategy(requested_workers=4, device_strategy="cpu", task_count=4)
    assert 1 <= hw["effective_workers"] <= 4
    assert hw["resolved_device"] == "cpu"
    assert hw["threads_per_worker"] >= 1


def test_sequential_and_parallel_processing_four_cameras(tmp_path: Path) -> None:
    clips = {
        cid: _make_clip(tmp_path / f"{cid}.mp4", frames=4)
        for cid in config.CAMERA_IDS
    }
    seq_out = tmp_path / "seq_out"
    seq_res_dir = tmp_path / "seq_res"
    par_out = tmp_path / "par_out"
    par_res_dir = tmp_path / "par_res"

    seq = run_sequential_processing(
        clips,
        frame_stride=2,
        save_annotated=False,
        output_dir=seq_out,
        save_results=True,
        results_dir=seq_res_dir,
        device_strategy="cpu",
    )
    assert seq["mode"] == "sequential"
    assert seq["worker_count"] == 1
    assert seq["cameras_succeeded"] == config.CAMERA_IDS
    assert seq["total_frames_processed"] == 8
    assert seq["total_execution_time"] > 0
    assert seq["aggregate_fps"] > 0
    assert len(seq["cpu_timeline"]) >= 1

    par = run_parallel_processing(
        clips,
        num_workers=2,
        frame_stride=2,
        save_annotated=False,
        output_dir=par_out,
        save_results=True,
        results_dir=par_res_dir,
        device_strategy="cpu",
    )
    assert par["mode"] == "parallel"
    assert par["worker_count"] == 2
    assert par["cameras_succeeded"] == config.CAMERA_IDS
    assert list(par["results"].keys()) == config.CAMERA_IDS
    assert par["total_frames_processed"] == 8
    assert par["total_execution_time"] > 0
    assert len(par["worker_pids"]) >= 1


def test_parallel_handles_worker_error_without_losing_valid_cameras(tmp_path: Path) -> None:
    clips = {
        "Camera_1": _make_clip(tmp_path / "c1.mp4", frames=4),
        "Camera_2": tmp_path / "missing_c2.mp4",
    }
    par = run_parallel_processing(
        clips,
        num_workers=2,
        frame_stride=2,
        save_annotated=False,
        save_results=False,
        device_strategy="cpu",
    )
    assert "Camera_1" in par["cameras_succeeded"]
    assert "Camera_2" in par["errors"]
    assert par["results"]["Camera_2"]["status"] == "Error"
