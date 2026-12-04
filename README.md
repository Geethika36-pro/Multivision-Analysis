
# MultiVision – A Distributed Multi-Camera Video Analysis System Using Parallel Computing

MultiVision is an end-to-end multi-camera video surveillance and parallel computing application built with **Python 3.12**, **OpenCV**, **Ultralytics YOLO11n**, **Python Multiprocessing**, **Flask**, **Streamlit**, **Plotly**, **PyArrow**, **NumPy**, and **Psutil**.

It models a centralized processing node that receives recorded video feeds from four distributed camera sources (`Camera_1` – College Entrance, `Camera_2` – College Corridor, `Camera_3` – Parking Area, `Camera_4` – Library) over a local Wi-Fi/LAN network, performs YOLO11n object detection for people and vehicles, evaluates crowd density and restricted-zone intrusion alerts, and quantitatively benchmarks **Sequential** versus **Parallel (Multiprocessing)** execution.

## Project Objectives

1. Distributed video ingestion using Flask.
2. Detect people and vehicles using YOLO11n.
3. Compare sequential and multiprocessing execution.
4. Generate crowd density and restricted-zone intrusion alerts.
5. Evaluate execution time, FPS, CPU utilization, memory usage, speedup, and parallel efficiency.
6. Display results through an interactive Streamlit dashboard.

## Technologies Used

- Python 3.12
- OpenCV
- YOLO11n / Ultralytics
- Python Multiprocessing
- Flask
- Streamlit
- Plotly
- NumPy
- PyArrow
- Psutil

## System Architecture

Four camera sources send video feeds to a centralized Flask server. The processing engine performs sequential or parallel object detection. The results are passed to analytics and performance modules and displayed on the Streamlit dashboard.

## Project Structure

```text
multivision_analysis/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── source/
├── server/
├── detection/
├── parallel/
├── analytics/
├── performance/
├── dashboard/
├── videos/
├── results/
├── models/
├── output/
└── tests/
```

## Performance Evaluation

The system compares sequential and parallel processing using:

- Execution Time
- Aggregate FPS
- CPU Utilization
- Memory Usage
- Speedup
- Parallel Efficiency

**Speedup:**

Speedup = Sequential Execution Time / Parallel Execution Time

**Parallel Efficiency:**

Efficiency = (Speedup / Number of Workers) × 100

## Running the Project

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Launch the dashboard:

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Team Collaboration

The project covers video source management, network communication, parallel processing, object detection, alert analytics, dashboard development, and performance evaluation.
