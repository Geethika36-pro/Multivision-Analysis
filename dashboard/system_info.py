"""Page 5: System Information & Environment Diagnostics."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List

import plotly.graph_objects as go
import psutil
import streamlit as st
import torch

import config
from analytics.tabular import get_pandas
from dashboard.theme import (
    apply_dark_plotly_layout,
    render_data_table,
    render_kpi_card,
    render_page_banner,
    status_badge,
)
from performance.benchmark import load_latest_benchmark
from source.video_upload import get_ready_video_paths


def _detect_gpu_info() -> Dict[str, Any]:
    cuda_avail = torch.cuda.is_available()
    info: Dict[str, Any] = {
        "torch_cuda_available": cuda_avail,
        "torch_version": torch.__version__,
        "hardware_gpu": "Not detected",
        "vram_mb": "N/A",
        "driver": "N/A",
    }
    if cuda_avail:
        info["hardware_gpu"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["vram_mb"] = f"{props.total_memory // (1024 * 1024)} MiB"
        return info

    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [
                    nvsmi,
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            line = (proc.stdout or "").strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                info["hardware_gpu"] = parts[0]
                info["vram_mb"] = parts[1]
                info["driver"] = parts[2]
        except Exception:
            pass
    return info


def render() -> None:
    render_page_banner(
        "System Information & Hardware Telemetry",
        "Live CPU, memory, GPU, worker allocation, and Windows Python environment diagnostics.",
    )

    ready_videos = get_ready_video_paths()
    latest_bench = load_latest_benchmark()
    vm = psutil.virtual_memory()
    phys_cores = psutil.cpu_count(logical=False) or 0
    logical_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 0
    total_cpu = psutil.cpu_percent(interval=0.2)
    per_core = psutil.cpu_percent(interval=None, percpu=True)
    gpu_info = _detect_gpu_info()

    worker_count = (
        latest_bench["comparison"]["worker_count"]
        if latest_bench
        else config.DEFAULT_WORKER_COUNT
    )
    proc_status = st.session_state.get("processing_status", "Idle")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Configured Cameras", str(len(config.CAMERA_IDS)), "Camera_1 to Camera_4")
    with k2:
        render_kpi_card("Uploaded Videos", f"{len(ready_videos)} / {len(config.CAMERA_IDS)}", "Validated video feeds")
    with k3:
        render_kpi_card("Processing Workers", str(worker_count), f"Default: {config.DEFAULT_WORKER_COUNT} | Max: {logical_cores}")
    with k4:
        st.markdown(
            f"""
            <div class="mv-card">
                <div class="mv-kpi-label">Processing Status</div>
                <div style="margin-top:6px;">{status_badge(proc_status)}</div>
                <div class="mv-kpi-sub" style="margin-top:8px;">YOLO11n ({config.MODEL_NAME})</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("CPU & Memory Specifications")
        specs = [
            {"Property": "Operating System", "Value": platform.platform()},
            {"Property": "Python Version", "Value": sys.version.split()[0]},
            {"Property": "Processor", "Value": platform.processor() or platform.machine()},
            {"Property": "Physical / Logical CPU Cores", "Value": f"{phys_cores} physical / {logical_cores} logical"},
            {"Property": "Current CPU Utilization", "Value": f"{total_cpu:.1f}%"},
            {"Property": "Total System RAM", "Value": f"{vm.total / (1024 ** 3):.2f} GB"},
            {"Property": "Available System RAM", "Value": f"{vm.available / (1024 ** 3):.2f} GB ({100 - vm.percent:.1f}% free)"},
            {"Property": "Used Memory", "Value": f"{vm.used / (1024 ** 3):.2f} GB ({vm.percent:.1f}%)"},
        ]
        render_data_table(specs)

    with c_right:
        st.subheader("GPU & Acceleration Status")
        gpu_rows = [
            {"Property": "Hardware GPU", "Value": gpu_info["hardware_gpu"]},
            {"Property": "Total VRAM", "Value": gpu_info["vram_mb"]},
            {"Property": "NVIDIA Driver", "Value": gpu_info["driver"]},
            {"Property": "PyTorch Build", "Value": gpu_info["torch_version"]},
            {"Property": "torch.cuda.is_available()", "Value": str(gpu_info["torch_cuda_available"])},
            {
                "Property": "Active Compute Backend",
                "Value": "CUDA GPU" if gpu_info["torch_cuda_available"] else "CPU Multiprocessing",
            },
        ]
        render_data_table(gpu_rows)
        if not gpu_info["torch_cuda_available"] and gpu_info["hardware_gpu"] != "Not detected":
            st.info(
                "An NVIDIA GPU is present in hardware, while the installed PyTorch wheel is CPU-only. "
                "MultiVision runs safely on CPU multiprocessing unless a CUDA-enabled PyTorch wheel is installed."
            )

    # Per-Core CPU chart
    if per_core:
        fig_cores = go.Figure(
            data=[
                go.Bar(
                    x=[f"Core {i}" for i in range(len(per_core))],
                    y=per_core,
                    marker_color="#00D4FF",
                    text=[f"{v:.0f}%" for v in per_core],
                    textposition="auto",
                )
            ]
        )
        fig_cores.update_yaxes(title_text="Load (%)", range=[0, 105])
        apply_dark_plotly_layout(fig_cores, "Live Per-Core CPU Utilization", height=300)
        st.plotly_chart(fig_cores, use_container_width=True)

    # Environment & Application Control Diagnostics
    st.subheader("Python Library & Windows Application Control Diagnostics")
    pd_mod, pd_err = get_pandas()
    if pd_err:
        st.warning(
            "Windows Application Control (Smart App Control) is currently blocking a compiled Pandas extension "
            f"(`{pd_err}`). MultiVision automatically uses PyArrow + NumPy + CSV fallbacks so all analytics "
            "and dashboard tables continue operating normally without disabling Windows security."
        )

    pkg_rows: List[Dict[str, str]] = []
    for label, mod_name in [
        ("OpenCV (cv2)", "cv2"),
        ("Ultralytics (YOLO11n)", "ultralytics"),
        ("PyTorch", "torch"),
        ("Flask", "flask"),
        ("Streamlit", "streamlit"),
        ("Plotly", "plotly"),
        ("NumPy", "numpy"),
        ("PyArrow", "pyarrow"),
        ("Psutil", "psutil"),
        ("Pandas", "pandas"),
    ]:
        if mod_name == "pandas":
            if pd_mod is not None:
                pkg_rows.append({"Package": label, "Status": "Loaded", "Version / Note": getattr(pd_mod, "__version__", "OK")})
            else:
                pkg_rows.append({"Package": label, "Status": "Blocked (Fallback Active)", "Version / Note": pd_err or "Blocked"})
            continue
        try:
            __import__(mod_name)
            try:
                ver = importlib.metadata.version(mod_name if mod_name != "cv2" else "opencv-python")
            except importlib.metadata.PackageNotFoundError:
                ver = "Loaded"
            pkg_rows.append({"Package": label, "Status": "Loaded", "Version / Note": ver})
        except Exception as exc:
            pkg_rows.append({"Package": label, "Status": "Error", "Version / Note": str(exc)})

    render_data_table(pkg_rows)
