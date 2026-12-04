"""Page 2: Camera Monitoring & Video Source Management."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict

import streamlit as st

import config
from dashboard.theme import render_page_banner, status_badge
from detection.detector import load_all_latest_detections
from source.client import (
    check_server_health,
    simulate_multi_laptop_upload,
    upload_video_to_server,
)
from source.sample_videos import generate_demo_videos
from source.video_upload import (
    VideoValidationError,
    assign_local_video,
    get_all_camera_videos,
    get_ready_video_paths,
)


def _render_upload_panel() -> None:
    with st.expander("Video Source Assignment & Flask Network Transfer", expanded=False):
        tab_local, tab_net = st.tabs(
            ["Local Video Selection / Upload", "Flask Network Client & Multi-Laptop Simulation"]
        )

        with tab_local:
            col_a, col_b = st.columns(2)
            with col_a:
                target_cam = st.selectbox(
                    "Target Camera",
                    options=config.CAMERA_IDS,
                    format_func=lambda cid: config.CAMERAS[cid].display_name,
                    key="local_cam_select",
                )
                uploaded_file = st.file_uploader(
                    "Upload a video file from this computer",
                    type=[ext.lstrip(".") for ext in sorted(config.SUPPORTED_VIDEO_EXTENSIONS)],
                    key="local_file_uploader",
                )
                if uploaded_file is not None and st.button("Assign Uploaded File", type="primary"):
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=Path(uploaded_file.name).suffix
                    ) as tmp:
                        tmp.write(uploaded_file.getbuffer())
                        tmp_path = Path(tmp.name)
                    try:
                        # Save using original filename inside camera directory
                        dest_tmp = tmp_path.parent / uploaded_file.name
                        tmp_path.replace(dest_tmp)
                        meta = assign_local_video(dest_tmp, target_cam)
                        dest_tmp.unlink(missing_ok=True)
                        st.success(
                            f"Assigned `{meta['filename']}` ({meta['resolution']}, "
                            f"{meta['duration_sec']}s) to {target_cam}."
                        )
                        st.rerun()
                    except (VideoValidationError, OSError) as exc:
                        st.error(f"Validation failed: {exc}")

            with col_b:
                st.markdown("**Or assign by local filesystem path:**")
                path_cam = st.selectbox(
                    "Camera ID",
                    options=config.CAMERA_IDS,
                    key="path_cam_select",
                )
                local_path_str = st.text_input(
                    "Local Video Path (e.g. D:\\clips\\entrance.mp4)",
                    key="local_path_input",
                )
                if st.button("Load from Local Path"):
                    if not local_path_str.strip():
                        st.warning("Enter a valid video file path.")
                    else:
                        try:
                            meta = assign_local_video(local_path_str.strip(), path_cam)
                            st.success(f"Loaded `{meta['filename']}` for {path_cam}.")
                            st.rerun()
                        except (FileNotFoundError, VideoValidationError) as exc:
                            st.error(str(exc))

            st.markdown("---")
            if st.button("Generate 4 Demo Sample Videos (Local Test Set)"):
                with st.spinner("Generating 4 sample MP4 streams into videos/camera_1..4..."):
                    generated = generate_demo_videos()
                st.success(f"Generated and registered {len(generated)} demo camera videos.")
                st.rerun()

        with tab_net:
            n1, n2, n3 = st.columns([1.4, 0.8, 1.0])
            with n1:
                server_ip = st.text_input("Flask Server IP", value=config.CLIENT_SERVER_IP)
            with n2:
                server_port = st.number_input(
                    "Port", min_value=1, max_value=65535, value=config.CLIENT_SERVER_PORT
                )
            with n3:
                st.write("")
                st.write("")
                if st.button("Check Flask Server Health"):
                    status = check_server_health(server_ip, int(server_port))
                    if status["reachable"]:
                        st.success(f"Server reachable at {status['url']}")
                    else:
                        st.error(f"Server unreachable: {status.get('error', 'No response')}")

            st.caption(
                "To test distributed upload on one laptop, start the Flask server "
                "(`python -m server.server`) and trigger a 4-camera concurrent simulated transfer."
            )
            if st.button("Simulate 4-Laptop Concurrent Upload via Flask"):
                ready = get_ready_video_paths()
                if not ready:
                    st.warning("Assign at least one local video first before simulating network transfer.")
                else:
                    with st.spinner("Uploading camera videos concurrently to Flask server..."):
                        outcomes = simulate_multi_laptop_upload(
                            ready, server_ip=server_ip, port=int(server_port), concurrent=True
                        )
                    ok_count = sum(1 for o in outcomes if o.get("success"))
                    if ok_count == len(outcomes):
                        st.success(f"All {ok_count} camera streams uploaded via Flask successfully.")
                        st.rerun()
                    else:
                        for o in outcomes:
                            if o.get("success"):
                                st.success(f"{o['camera_id']}: {o['message']}")
                            else:
                                st.error(f"{o['camera_id']}: {o['message']}")

            st.markdown("**Single Camera Network Upload:**")
            sc1, sc2 = st.columns(2)
            with sc1:
                net_cam = st.selectbox("Camera", config.CAMERA_IDS, key="net_single_cam")
            with sc2:
                net_path = st.text_input("Video File Path to Send", key="net_single_path")
            if st.button("Send Video to Flask Server"):
                res = upload_video_to_server(net_path, net_cam, server_ip=server_ip, port=int(server_port))
                if res["success"]:
                    st.success(res["message"])
                    st.rerun()
                else:
                    st.error(res["message"])


def _render_camera_card(cam_info: Dict, det: Dict | None) -> None:
    cid = cam_info["camera_id"]
    cfg = config.CAMERAS[cid]
    upload_status = cam_info.get("upload_status", "Missing")
    proc_status = det.get("status", "Not Analyzed") if det else "Awaiting Run"

    st.markdown(
        f"""
        <div class="mv-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <strong style="font-size:1.05rem;color:#F8FAFC;">Camera {cid.split('_')[1]} – {cfg.short_name}</strong>
                    <div style="font-size:0.8rem;color:#94A3B8;">{cfg.location} ({cid})</div>
                </div>
                <div>{status_badge(upload_status)} {status_badge(proc_status)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filename = cam_info.get("filename") or "No video assigned"
    duration = cam_info.get("duration_sec", 0.0)
    resolution = cam_info.get("resolution", "N/A")
    st.caption(f"File: `{filename}` | Resolution: `{resolution}` | Duration: `{duration}s`")

    m1, m2, m3, m4 = st.columns(4)
    if det and det.get("status") == "Completed":
        m1.metric("People (Peak)", det.get("people_count", 0), help=f"Total frame detections: {det.get('total_people_detections', 0)}")
        m2.metric("Vehicles (Peak)", det.get("vehicle_count", 0), help=f"Total frame detections: {det.get('total_vehicle_detections', 0)}")
        m3.metric("Proc FPS", f"{det.get('fps', 0.0):.2f}")
        m4.metric("Proc Time", f"{det.get('processing_time', 0.0):.2f} s")

        breakdown = det.get("class_breakdown", {})
        st.caption(
            "Detections (cumulative frames): "
            + ", ".join(f"{k}: {v}" for k, v in breakdown.items())
        )
    else:
        m1.metric("People (Peak)", "—")
        m2.metric("Vehicles (Peak)", "—")
        m3.metric("Proc FPS", "—")
        m4.metric("Proc Time", "—")
        if det and det.get("status") == "Error":
            st.error(det.get("error", "Processing failed"))

    orig_path = cam_info.get("file_path")
    ann_path = det.get("annotated_video_path") if det else None
    prev_path = det.get("preview_image_path") if det else None

    view_tabs = st.tabs(["Annotated Preview", "Annotated Video", "Original Video"])
    with view_tabs[0]:
        if prev_path and Path(prev_path).exists():
            st.image(prev_path, caption=f"{cid} Peak Activity Annotated Frame", use_container_width=True)
        else:
            st.caption("Annotated preview frame will appear after running detection.")
    with view_tabs[1]:
        if ann_path and Path(ann_path).exists():
            st.video(ann_path)
            with open(ann_path, "rb") as vf:
                st.download_button(
                    f"Download {cid} Annotated MP4",
                    data=vf.read(),
                    file_name=Path(ann_path).name,
                    mime="video/mp4",
                    key=f"dl_ann_{cid}",
                )
        else:
            st.caption("Annotated video not generated yet.")
    with view_tabs[2]:
        if orig_path and Path(orig_path).exists():
            st.video(orig_path)
        else:
            st.caption("No source video assigned.")


def render() -> None:
    render_page_banner(
        "Camera Monitoring & Video Management",
        "Manage the four camera video feeds, inspect YOLO11n detections, and review original vs annotated video streams.",
    )
    _render_upload_panel()

    videos = get_all_camera_videos()
    detections = load_all_latest_detections()

    row1 = st.columns(2)
    with row1[0]:
        _render_camera_card(videos[0], detections.get(videos[0]["camera_id"]))
    with row1[1]:
        _render_camera_card(videos[1], detections.get(videos[1]["camera_id"]))

    st.markdown("---")

    row2 = st.columns(2)
    with row2[0]:
        _render_camera_card(videos[2], detections.get(videos[2]["camera_id"]))
    with row2[1]:
        _render_camera_card(videos[3], detections.get(videos[3]["camera_id"]))
