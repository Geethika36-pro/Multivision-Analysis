# MultiVision – A Distributed Multi-Camera Video Analysis System Using Parallel Computing

MultiVision is an end-to-end multi-camera video surveillance and parallel computing application built with **Python 3.12**, **OpenCV**, **Ultralytics YOLO11n**, **Python Multiprocessing**, **Flask**, **Streamlit**, **Plotly**, **PyArrow**, **NumPy**, and **Psutil**.

It models a centralized processing node that receives recorded video feeds from four distributed camera sources (`Camera_1` – College Entrance, `Camera_2` – College Corridor, `Camera_3` – Parking Area, `Camera_4` – Library) over a local Wi-Fi/LAN network, performs real YOLO11n object detection for people and vehicles, evaluates crowd density and restricted-zone intrusion alerts, and quantitatively benchmarks **Sequential** versus **Parallel (Multiprocessing)** execution.

---

## 1. Objectives

1. **Distributed Video Ingestion**: Accept recorded video feeds from four camera clients over HTTP using a Flask client–server architecture (with single-laptop simulation support).
2. **Deep Learning Detection**: Detect `person`, `car`, `motorcycle`, `bus`, and `truck` across video frames using Ultralytics **YOLO11n** and OpenCV.
3. **Process-Based Parallelism**: Compare single-process sequential video execution against Windows-safe `spawn` multiprocessing worker pools.
4. **Automated Surveillance Analytics**: Trigger configurable **High Crowd Density Alerts** and **Restricted-Zone Intrusion Alerts** (polygon intersection).
5. **Empirical Performance Evaluation**: Measure real wall-clock execution time, aggregate FPS, CPU utilization over time, memory footprint, **Speedup**, and **Parallel Efficiency** without synthetic or fabricated metrics.
6. **Control-Room Dashboard**: Present live camera cards, alerts, annotated outputs, hardware telemetry, and interactive Plotly performance charts in a dark-themed Streamlit dashboard.

---

## 2. System Architecture

```text
+-----------------------+       HTTP POST /upload       +-------------------------------+
| Camera 1 (Entrance)   | ----------------------------> |                               |
| Camera 2 (Corridor)   | ----------------------------> |  Flask Central Video Server   |
| Camera 3 (Parking)    | ----------------------------> |  (server/server.py)           |
| Camera 4 (Library)    | ----------------------------> |  Validates & saves to         |
+-----------------------+       (Wi-Fi / LAN)           |  videos/camera_1..4/          |
                                                        +---------------+---------------+
                                                                        |
                                                                        v
                                                        +-------------------------------+
                                                        |  Processing Engine            |
                                                        |  - Sequential (1 process)     |
                                                        |  - Parallel (Multiprocessing) |
                                                        |  - YOLO11n + OpenCV           |
                                                        +---------------+---------------+
                                                                        |
                          +---------------------------------------------+--------------------------------------------+
                          v                                             v                                            v
           +------------------------------+            +--------------------------------+           +-------------------------------+
           | Detections & Annotated Video |            | Analytics & Alert Engine       |           | Benchmark & Telemetry         |
           | results/detections/*.json    |            | - Crowd Density Monitor        |           | results/benchmarks/*.json|csv |
           | output/annotated/*.mp4|.jpg  |            | - Polygon Intrusion Detection  |           | psutil CPU & RAM timelines    |
           +--------------+---------------+            +---------------+----------------+           +---------------+---------------+
                          |                                            |                                            |
                          +--------------------------------------------+--------------------------------------------+
                                                                       v
                                                        +-------------------------------+
                                                        | Streamlit Control-Room UI     |
                                                        | (app.py + dashboard/*.py)     |
                                                        +-------------------------------+
```

---

## 3. Technologies Used

| Component | Library / Tool | Purpose |
| :--- | :--- | :--- |
| Computer Vision | `opencv-python` | Video validation, frame decoding, bounding-box & polygon rendering |
| Object Detection | `ultralytics`, `torch`, `torchvision` | Pretrained **YOLO11n** (`models/yolo11n.pt`) inference |
| Parallel Computing | `multiprocessing` (`spawn`), `concurrent.futures` | Process-based task parallelism across camera feeds |
| Network Transfer | `flask`, `requests` | Client–server video upload over LAN/Wi-Fi |
| Dashboard & Charts | `streamlit`, `plotly` | Dark surveillance UI and 5 interactive performance charts |
| Analytics & Tables | `numpy`, `pyarrow`, `pandas` | Structured analytics, CSV export, and tabular display |
| System Telemetry | `psutil` | Live & time-series CPU and RAM utilization monitoring |
| Automated Testing | `pytest` | Unit and integration test suite |

---

## 4. Project Folder Structure

```text
D:\multivision_analysis\
├── app.py                          # Main Streamlit dashboard entrypoint
├── config.py                       # Central paths, camera registry, thresholds, and defaults
├── requirements.txt                # Python dependencies
├── README.md                       # Complete project documentation
├── .streamlit/
│   └── config.toml                 # Dark surveillance theme & upload size config
├── source/
│   ├── video_upload.py             # Video validation, metadata extraction, folder storage
│   ├── client.py                   # Flask HTTP client & 4-laptop concurrent upload simulator
│   └── sample_videos.py            # Demo MP4 generator using Ultralytics' bundled test assets
├── server/
│   └── server.py                   # Flask central reception server (/health, /cameras, /upload)
├── detection/
│   └── detector.py                 # Reusable YOLO11n process_video(video_path, camera_id) engine
├── parallel/
│   └── multiprocessing_engine.py   # Hardware-aware spawn multiprocessing worker pool
├── analytics/
│   ├── crowd_monitor.py            # High crowd density alerts & history persistence
│   ├── intrusion_detection.py      # Polygon intersection restricted-zone intrusion alerts
│   └── tabular.py                  # Pandas integration with PyArrow/CSV Application Control fallback
├── performance/
│   ├── sequential.py               # Single-process sequential baseline
│   ├── metrics.py                  # Speedup, parallel efficiency, and psutil telemetry monitor
│   └── benchmark.py                # Consistent sequential vs parallel benchmark & JSON/CSV logs
├── dashboard/
│   ├── theme.py                    # Dark control-room CSS and Plotly dark templates
│   ├── overview.py                 # Page 1: Overview Dashboard
│   ├── camera_monitor.py           # Page 2: Camera Monitoring & Video Upload
│   ├── alerts.py                   # Page 3: Alerts & Surveillance Rules
│   ├── performance.py              # Page 4: Performance Analysis (5 Plotly charts)
│   └── system_info.py              # Page 5: System Info & Environment Diagnostics
├── videos/
│   ├── camera_1/
│   ├── camera_2/
│   ├── camera_3/
│   └── camera_4/
├── results/
│   ├── detections/
│   ├── alerts/
│   └── benchmarks/
├── models/
│   └── yolo11n.pt
├── output/
│   └── annotated/
└── tests/
    ├── test_video_and_flask.py
    ├── test_detector.py
    ├── test_parallel_and_sequential.py
    ├── test_analytics.py
    ├── test_benchmark.py
    └── test_dashboard_integration.py
```

---

## 5. Installation Instructions (Windows PowerShell)

1. **Activate the Python 3.12 virtual environment**:
   ```powershell
   cd D:\multivision_analysis
   .\venv\Scripts\Activate.ps1
   ```
2. **Verify Python version**:
   ```powershell
   python --version
   ```
3. **Install dependencies (if setting up a fresh environment)**:
   ```powershell
   pip install -r requirements.txt
   ```
4. **Verify YOLO11n model weights**:
   Weights are stored at `D:\multivision_analysis\models\yolo11n.pt`. If absent, Ultralytics downloads `yolo11n.pt` automatically on first run when internet access is available.

### Windows Application Control (Smart App Control) Note
On Windows 11 systems with **Smart App Control** enabled (`VerifiedAndReputablePolicyState = 1`), unsigned compiled `.pyd` extensions (such as `pandas\_libs\_ujson.cp312-win_amd64.pyd`) may be blocked with `WinError 4551` (`An Application Control policy has blocked this file`).
- **Authorized Remediation**: Have your system administrator sign or allowlist the virtual environment's binaries through Windows Defender Application Control (WDAC) / AppLocker policy, or review Smart App Control policy in Windows Security.
- **Built-in Resilience**: `analytics/tabular.py` checks `pandas` cleanly and automatically falls back to `pyarrow.Table`, `numpy`, and stdlib `csv` when `pandas` is blocked, allowing the entire MultiVision pipeline and Streamlit dashboard to operate without disabling Windows security.

---

## 6. Running MultiVision (Step-by-Step Windows Commands)

### Step A: Prepare Four Videos (Real Clips or Demo Test Videos)
- **Option 1 — Use your own recorded MP4/AVI/MOV/MKV files**:
  Place one video in each of `videos\camera_1\`, `videos\camera_2\`, `videos\camera_3\`, `videos\camera_4\`, or upload them through the dashboard's **Camera Monitoring** page.
  For legally usable real surveillance/pedestrian clips, download Creative Commons / royalty-free clips from **Pexels**, **Pixabay**, or academic datasets such as **MOTChallenge**.
- **Option 2 — Generate the 4 built-in demo clips**:
  ```powershell
  .\venv\Scripts\python.exe -m source.sample_videos
  ```

### Step B: Run the Flask Central Video Server (Network Mode)
On the central processing laptop:
```powershell
.\venv\Scripts\python.exe -m server.server --host 0.0.0.0 --port 5000
```
To verify server health:
```powershell
curl.exe http://127.0.0.1:5000/health
```

### Step C: Upload Videos from Client Laptops (or Simulate Locally)
- **From a separate laptop on the same Wi-Fi network** (replace `<CENTRAL_IP>` with the server's LAN IP, e.g., `192.168.1.25`):
  ```powershell
  python -m source.client --host <CENTRAL_IP> --port 5000 --camera Camera_1 --video C:\path\to\entrance.mp4
  ```
- **Simulate 4 laptops uploading concurrently on one Windows machine**:
  ```powershell
  .\venv\Scripts\python.exe -m source.client --host 127.0.0.1 --port 5000 --simulate `
    Camera_1=videos\camera_1\camera_1_entrance.mp4 `
    Camera_2=videos\camera_2\camera_2_corridor.mp4 `
    Camera_3=videos\camera_3\camera_3_parking.mp4 `
    Camera_4=videos\camera_4\camera_4_library.mp4
  ```

### Step D: Run Object Detection (Single Camera)
```powershell
.\venv\Scripts\python.exe -c "from detection.detector import process_video; print(process_video('videos/camera_1/camera_1_entrance.mp4', 'Camera_1')['fps'])"
```

### Step E: Run Sequential Processing
```powershell
.\venv\Scripts\python.exe -c "from source.video_upload import get_ready_video_paths; from performance.sequential import run_sequential_processing; r = run_sequential_processing(get_ready_video_paths()); print(r['total_execution_time'], r['aggregate_fps'])"
```

### Step F: Run Parallel Processing (Multiprocessing)
```powershell
.\venv\Scripts\python.exe -m parallel.multiprocessing_engine --workers 4 --stride 1
```

### Step G: Run Sequential vs. Parallel Benchmarks
```powershell
.\venv\Scripts\python.exe -m performance.benchmark --workers 2 --stride 1
.\venv\Scripts\python.exe -m performance.benchmark --workers 4 --stride 1
```

### Step H: Launch the Streamlit Dashboard
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```
> **Note**: Always use `.\venv\Scripts\python.exe -m streamlit run app.py` instead of `streamlit.exe` on Windows systems with Smart App Control, because pip-generated `.exe` shims (`venv\Scripts\streamlit.exe`) are unsigned and may be blocked by Application Control.
Open the URL printed in the terminal (default: `http://localhost:8501`).

---

## 7. Expected Inputs and Outputs

- **Inputs**:
  - Four camera video files (`.mp4`, `.avi`, `.mov`, `.mkv`, `.wmv`, `.m4v`) stored in `videos/camera_1..4/`.
  - Configurable parameters: worker count, compute device (`auto`/`cpu`/`cuda`), frame stride, confidence threshold, per-camera crowd thresholds, and restricted-zone polygons (`results/alert_config.json`).
- **Outputs**:
  - **Detection JSONs**: `results/detections/Camera_1_latest.json` .. `Camera_4_latest.json` (peak simultaneous counts, cumulative per-frame detection counts, class breakdown, per-frame bounding boxes, processing time, and FPS).
  - **Annotated Videos & Previews**: `output/annotated/Camera_X_annotated.mp4` and `output/annotated/Camera_X_preview.jpg`.
  - **Alerts History**: `results/alerts/alerts_history.json`.
  - **Benchmark Logs**: `results/benchmarks/benchmark_latest.json`, `benchmark_history.json`, and `benchmark_history.csv`.

---

## 8. Running Automated Tests

```powershell
.\venv\Scripts\python.exe -m pytest tests -v
```

---

## 9. Troubleshooting

| Issue | Cause & Resolution |
| :--- | :--- |
| `WinError 4551` / `DLL load failed while importing _ujson` | Windows Smart App Control is blocking unsigned `pandas` binaries. MultiVision automatically uses PyArrow/NumPy/CSV fallbacks. To restore `pandas`, allowlist or sign the `.pyd` binaries via authorized WDAC/AppLocker policy. |
| `Connection error` during client upload | Ensure `server.server` is running on the central laptop, firewall allows TCP port `5000`, and `--host` matches the server's Wi-Fi IPv4 address (`ipconfig`). |
| Annotated `.mp4` does not play in a browser tab | OpenCV writes `mp4v` by default when OpenH264 is absent. Use the **Annotated Preview** image tab or click **Download Annotated MP4** to view in VLC / Windows Media Player. |
| Parallel speedup < `N` workers on CPU | PyTorch already parallelizes matrix operations across CPU cores in sequential mode, and Windows `spawn` workers incur per-process startup + weight-loading overhead and shared RAM bandwidth limits. Compare `--workers 2` vs `--workers 4` in **Performance Analysis** to observe real hardware scaling. |
