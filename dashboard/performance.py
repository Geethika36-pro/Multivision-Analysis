"""Page 4: Sequential vs Parallel Performance Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import plotly.graph_objects as go
import streamlit as st

import config
from dashboard.theme import (
    apply_dark_plotly_layout,
    render_data_table,
    render_kpi_card,
    render_page_banner,
)
from performance.benchmark import (
    BENCHMARK_HISTORY_CSV,
    load_benchmark_history,
    load_latest_benchmark,
)


def render() -> None:
    render_page_banner(
        "Parallel Computing Performance Analysis",
        "Actual measured comparison between single-process Sequential execution and Python Multiprocessing Parallel execution.",
    )

    with st.expander("Performance Formulas & Parallel Computing Methodology", expanded=False):
        st.markdown(
            """
            - **Speedup ($S$)**:
              $$S = \\frac{T_{\\text{sequential}}}{T_{\\text{parallel}}}$$
              Measures how many times faster the parallel multiprocessing pipeline completes the exact same 4-camera workload compared to sequential execution.
            - **Parallel Efficiency ($E$)**:
              $$E = \\left(\\frac{S}{N_{\\text{workers}}}\\right) \\times 100\\%$$
              Indicates how effectively each spawned worker process contributes to speedup (100% = ideal linear scaling).
            - **Practical Factors**: Process spawn overhead on Windows (`spawn`), per-worker YOLO11n weight loading, PyTorch OpenMP thread contention (mitigated via `threads_per_worker`), disk/video decoding I/O, and available RAM/GPU VRAM all influence observed efficiency.
            """
        )

    history = load_benchmark_history()
    latest = load_latest_benchmark()

    if not latest:
        st.warning(
            "No benchmark measurements recorded yet. Assign videos to all four cameras "
            "and click **Run Full Benchmark** in the sidebar (or run `python -m performance.benchmark`)."
        )
        return

    run_options = {
        f"{item.get('run_id')} | workers={item.get('comparison', {}).get('worker_count')} | speedup={item.get('comparison', {}).get('speedup')}x": item
        for item in history
    }
    selected_label = st.selectbox("Select Benchmark Run to Inspect", list(run_options.keys()))
    bench = run_options[selected_label]
    comp = bench["comparison"]
    seq = bench["sequential"]
    par = bench["parallel"]

    # KPI Cards
    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card(
            "Sequential Execution Time",
            f"{comp['sequential_execution_time']:.3f} s",
            f"Aggregate FPS: {comp['sequential_fps']:.2f}",
        )
    with r1[1]:
        render_kpi_card(
            "Parallel Execution Time",
            f"{comp['parallel_execution_time']:.3f} s",
            f"Aggregate FPS: {comp['parallel_fps']:.2f}",
        )
    with r1[2]:
        render_kpi_card(
            "Measured Speedup",
            f"{comp['speedup']:.2f}x",
            f"Time saved: {comp['time_saved_sec']:.2f} s",
        )
    with r1[3]:
        render_kpi_card(
            "Parallel Efficiency",
            f"{comp['parallel_efficiency_pct']:.1f}%",
            f"Workers: {comp['worker_count']} | Device: {bench.get('device', 'cpu')}",
        )

    r2 = st.columns(4)
    with r2[0]:
        render_kpi_card("Sequential FPS", f"{comp['sequential_fps']:.2f}", f"Frames: {bench.get('frames_processed', 0)}")
    with r2[1]:
        render_kpi_card("Parallel FPS", f"{comp['parallel_fps']:.2f}", f"FPS gain: {comp.get('fps_improvement_pct', 0.0):+.1f}%")
    with r2[2]:
        render_kpi_card(
            "CPU Utilization (Avg / Peak)",
            f"{comp.get('parallel_avg_cpu_pct', 0):.1f}%",
            f"Seq avg: {comp.get('sequential_avg_cpu_pct', 0):.1f}% | Par peak: {comp.get('parallel_peak_cpu_pct', 0):.1f}%",
        )
    with r2[3]:
        render_kpi_card(
            "Worker Count",
            str(comp["worker_count"]),
            f"Threads/worker: {par.get('threads_per_worker', 'auto')} | PIDs: {len(par.get('worker_pids', []))}",
        )

    for note in par.get("hardware_notes", []):
        st.info(f"Hardware note: {note}")

    st.markdown("---")

    # Charts 1 & 2: Execution Time and FPS Comparison
    ch1, ch2 = st.columns(2)
    with ch1:
        fig_time = go.Figure(
            data=[
                go.Bar(
                    x=["Sequential (1 Process)", f"Parallel ({comp['worker_count']} Workers)"],
                    y=[comp["sequential_execution_time"], comp["parallel_execution_time"]],
                    marker_color=["#F59E0B", "#00D4FF"],
                    text=[
                        f"{comp['sequential_execution_time']:.2f}s",
                        f"{comp['parallel_execution_time']:.2f}s",
                    ],
                    textposition="auto",
                )
            ]
        )
        fig_time.update_yaxes(title_text="Execution Time (seconds)")
        apply_dark_plotly_layout(fig_time, "1. Sequential vs Parallel Execution Time", height=350)
        st.plotly_chart(fig_time, use_container_width=True)

    with ch2:
        fig_fps = go.Figure(
            data=[
                go.Bar(
                    x=["Sequential Aggregate FPS", "Parallel Aggregate FPS"],
                    y=[comp["sequential_fps"], comp["parallel_fps"]],
                    marker_color=["#A78BFA", "#34D399"],
                    text=[f"{comp['sequential_fps']:.2f}", f"{comp['parallel_fps']:.2f}"],
                    textposition="auto",
                )
            ]
        )
        fig_fps.update_yaxes(title_text="Frames Per Second (FPS)")
        apply_dark_plotly_layout(fig_fps, "2. Aggregate FPS Comparison", height=350)
        st.plotly_chart(fig_fps, use_container_width=True)

    # Charts 3 & 4: Speedup Visualization & Parallel Efficiency
    ch3, ch4 = st.columns(2)
    with ch3:
        ideal_speedup = float(comp["worker_count"])
        fig_speedup = go.Figure(
            data=[
                go.Bar(
                    name="Measured Speedup",
                    x=["Baseline (Sequential)", f"Parallel ({comp['worker_count']} Workers)", "Ideal Linear"],
                    y=[1.0, comp["speedup"], ideal_speedup],
                    marker_color=["#64748B", "#00D4FF", "#1E40AF"],
                    text=["1.00x", f"{comp['speedup']:.2f}x", f"{ideal_speedup:.2f}x"],
                    textposition="auto",
                )
            ]
        )
        fig_speedup.update_yaxes(title_text="Speedup Factor (x)")
        apply_dark_plotly_layout(fig_speedup, "3. Speedup Visualization vs Ideal Linear", height=350)
        st.plotly_chart(fig_speedup, use_container_width=True)

    with ch4:
        eff_val = float(comp["parallel_efficiency_pct"])
        fig_eff = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=eff_val,
                number={"suffix": "%", "font": {"color": "#F8FAFC"}},
                delta={"reference": 100.0, "suffix": "% vs Ideal"},
                gauge={
                    "axis": {"range": [0, max(120, eff_val + 10)], "tickcolor": "#94A3B8"},
                    "bar": {"color": "#34D399"},
                    "bgcolor": "#0E141E",
                    "bordercolor": "#24344D",
                    "steps": [
                        {"range": [0, 50], "color": "#2B1822"},
                        {"range": [50, 80], "color": "#242A1C"},
                        {"range": [80, 100], "color": "#112E28"},
                    ],
                },
            )
        )
        apply_dark_plotly_layout(fig_eff, "4. Parallel Efficiency (%)", height=350)
        st.plotly_chart(fig_eff, use_container_width=True)

    # Chart 5: CPU Utilization Over Time
    seq_samples = seq.get("cpu_timeline", [])
    par_samples = par.get("cpu_timeline", [])
    fig_cpu = go.Figure()
    if seq_samples:
        fig_cpu.add_trace(
            go.Scatter(
                x=[s["elapsed_sec"] for s in seq_samples],
                y=[s["cpu_percent"] for s in seq_samples],
                mode="lines+markers",
                name="Sequential CPU %",
                line=dict(color="#F59E0B", width=2),
            )
        )
    if par_samples:
        fig_cpu.add_trace(
            go.Scatter(
                x=[s["elapsed_sec"] for s in par_samples],
                y=[s["cpu_percent"] for s in par_samples],
                mode="lines+markers",
                name="Parallel CPU %",
                line=dict(color="#00D4FF", width=2.5),
            )
        )
    fig_cpu.update_xaxes(title_text="Elapsed Wall Time (s)")
    fig_cpu.update_yaxes(title_text="CPU Utilization (%)", range=[0, 105])
    apply_dark_plotly_layout(fig_cpu, "5. CPU Utilization Over Time (Sequential vs Parallel)", height=360)
    st.plotly_chart(fig_cpu, use_container_width=True)

    # Per-Camera Execution Breakdown
    seq_cams = seq.get("per_camera", {})
    par_cams = par.get("per_camera", {})
    cam_rows: List[Dict[str, Any]] = []
    for cid in bench.get("cameras", config.CAMERA_IDS):
        sr = seq_cams.get(cid, {})
        pr = par_cams.get(cid, {})
        cam_rows.append(
            {
                "Camera ID": cid,
                "Frames": pr.get("frames_processed", sr.get("frames_processed", 0)),
                "Seq Time (s)": sr.get("processing_time", 0.0),
                "Par Time (s)": pr.get("processing_time", 0.0),
                "Seq FPS": sr.get("fps", 0.0),
                "Par FPS": pr.get("fps", 0.0),
                "Worker PID": pr.get("worker_pid", "N/A"),
            }
        )
    st.subheader("Per-Camera Timing & Worker Allocation")
    render_data_table(cam_rows)

    # Benchmark History Table & Export
    st.subheader("Repeated Benchmark Runs History")
    hist_rows = [
        {
            "Run ID": item.get("run_id"),
            "Timestamp": item.get("timestamp"),
            "Workers": item.get("comparison", {}).get("worker_count"),
            "Stride": item.get("config", {}).get("frame_stride"),
            "Device": item.get("device"),
            "Seq Time (s)": item.get("comparison", {}).get("sequential_execution_time"),
            "Par Time (s)": item.get("comparison", {}).get("parallel_execution_time"),
            "Speedup": item.get("comparison", {}).get("speedup"),
            "Efficiency (%)": item.get("comparison", {}).get("parallel_efficiency_pct"),
            "Seq FPS": item.get("comparison", {}).get("sequential_fps"),
            "Par FPS": item.get("comparison", {}).get("parallel_fps"),
        }
        for item in history
    ]
    render_data_table(hist_rows)

    csv_file = Path(config.BENCHMARKS_DIR) / BENCHMARK_HISTORY_CSV
    if csv_file.exists():
        st.download_button(
            "Download Benchmark History (CSV)",
            data=csv_file.read_bytes(),
            file_name=BENCHMARK_HISTORY_CSV,
            mime="text/csv",
        )
