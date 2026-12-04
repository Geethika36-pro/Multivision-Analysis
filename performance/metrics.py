"""Performance metrics calculations and live psutil CPU/memory telemetry."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import psutil


def calculate_speedup(sequential_time: float, parallel_time: float) -> float:
    """Compute Speedup = Sequential Execution Time / Parallel Execution Time."""
    if sequential_time <= 0 or parallel_time <= 0:
        return 0.0
    return round(sequential_time / parallel_time, 4)


def calculate_parallel_efficiency(speedup: float, num_workers: int) -> float:
    """Compute Parallel Efficiency (%) = (Speedup / Number of Workers) * 100."""
    if speedup <= 0 or num_workers <= 0:
        return 0.0
    return round((speedup / num_workers) * 100.0, 2)


def calculate_fps_improvement(sequential_fps: float, parallel_fps: float) -> float:
    """Compute percentage change in aggregate FPS from sequential to parallel."""
    if sequential_fps <= 0:
        return 0.0
    return round(((parallel_fps - sequential_fps) / sequential_fps) * 100.0, 2)


def summarize_comparison(
    sequential_summary: Dict[str, Any],
    parallel_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute speedup, efficiency, and comparative metrics from actual run summaries."""
    seq_time = float(sequential_summary.get("total_execution_time", 0.0))
    par_time = float(parallel_summary.get("total_execution_time", 0.0))
    seq_fps = float(sequential_summary.get("aggregate_fps", 0.0))
    par_fps = float(parallel_summary.get("aggregate_fps", 0.0))
    workers = int(parallel_summary.get("worker_count", 1))

    speedup = calculate_speedup(seq_time, par_time)
    efficiency = calculate_parallel_efficiency(speedup, workers)
    fps_gain_pct = calculate_fps_improvement(seq_fps, par_fps)
    time_saved_sec = round(seq_time - par_time, 4)

    return {
        "sequential_execution_time": round(seq_time, 4),
        "parallel_execution_time": round(par_time, 4),
        "sequential_fps": round(seq_fps, 2),
        "parallel_fps": round(par_fps, 2),
        "worker_count": workers,
        "speedup": speedup,
        "parallel_efficiency_pct": efficiency,
        "fps_improvement_pct": fps_gain_pct,
        "time_saved_sec": time_saved_sec,
        "sequential_avg_cpu_pct": sequential_summary.get("avg_cpu_percent", 0.0),
        "parallel_avg_cpu_pct": parallel_summary.get("avg_cpu_percent", 0.0),
        "sequential_peak_cpu_pct": sequential_summary.get("peak_cpu_percent", 0.0),
        "parallel_peak_cpu_pct": parallel_summary.get("peak_cpu_percent", 0.0),
        "sequential_peak_mem_mb": sequential_summary.get("peak_memory_mb", 0.0),
        "parallel_peak_mem_mb": parallel_summary.get("peak_memory_mb", 0.0),
    }


class SystemResourceMonitor:
    """Background psutil sampler recording CPU and memory utilization over time."""

    def __init__(self, sample_interval_sec: float = 0.25) -> None:
        self.sample_interval_sec = max(0.1, float(sample_interval_sec))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: List[Dict[str, Any]] = []
        self._start_ts: float = 0.0

    def start(self) -> None:
        self._samples = []
        self._stop_event.clear()
        self._start_ts = time.perf_counter()
        # Prime psutil cpu_percent counter so first sample is meaningful.
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _capture_sample(self) -> Dict[str, Any]:
        vm = psutil.virtual_memory()
        return {
            "elapsed_sec": round(time.perf_counter() - self._start_ts, 3),
            "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 2),
            "memory_percent": round(float(vm.percent), 2),
            "memory_used_mb": round(vm.used / (1024 * 1024), 1),
            "memory_available_mb": round(vm.available / (1024 * 1024), 1),
        }

    def _run(self) -> None:
        while not self._stop_event.wait(self.sample_interval_sec):
            self._samples.append(self._capture_sample())

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        # Ensure at least one sample for very short test videos.
        if not self._samples:
            self._samples.append(self._capture_sample())

        cpu_vals = [s["cpu_percent"] for s in self._samples]
        mem_vals = [s["memory_used_mb"] for s in self._samples]
        mem_pcts = [s["memory_percent"] for s in self._samples]
        return {
            "samples": list(self._samples),
            "avg_cpu_percent": round(sum(cpu_vals) / len(cpu_vals), 2) if cpu_vals else 0.0,
            "peak_cpu_percent": round(max(cpu_vals), 2) if cpu_vals else 0.0,
            "avg_memory_percent": round(sum(mem_pcts) / len(mem_pcts), 2) if mem_pcts else 0.0,
            "peak_memory_mb": round(max(mem_vals), 1) if mem_vals else 0.0,
        }
