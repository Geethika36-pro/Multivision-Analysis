"""Page 3: Crowd Monitoring & Restricted-Zone Intrusion Alerts."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import streamlit as st

import config
from analytics.crowd_monitor import (
    clear_alert_history,
    evaluate_all_and_record,
    load_alert_history,
)
from analytics.intrusion_detection import load_alert_config, save_alert_config
from dashboard.theme import render_data_table, render_kpi_card, render_page_banner, status_badge
from detection.detector import load_all_latest_detections


def _parse_polygon_text(text: str) -> List[List[float]]:
    pts: List[List[float]] = []
    for raw_pair in text.split(";"):
        pair = raw_pair.strip()
        if not pair:
            continue
        parts = pair.split(",")
        if len(parts) != 2:
            raise ValueError(f"Invalid coordinate pair '{pair}'. Expected 'x,y'.")
        x, y = float(parts[0].strip()), float(parts[1].strip())
        pts.append([x, y])
    if len(pts) < 3:
        raise ValueError("A restricted zone polygon requires at least 3 vertices.")
    return pts


def _format_polygon(pts: List[List[float]]) -> str:
    return "; ".join(f"{p[0]:.2f},{p[1]:.2f}" for p in pts)


def render() -> None:
    render_page_banner(
        "Alerts & Surveillance Rules",
        "Configure per-camera crowd thresholds and restricted-zone polygons, and inspect triggered security alerts.",
    )

    alert_cfg = load_alert_config()
    history = load_alert_history()

    crowd_alerts = [a for a in history if "CROWD" in a.get("alert_type", "")]
    intrusion_alerts = [a for a in history if "INTRUSION" in a.get("alert_type", "")]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Total Logged Alerts", str(len(history)), "Persisted surveillance events")
    with k2:
        render_kpi_card("High Crowd Density Alerts", str(len(crowd_alerts)), "People count exceeded threshold")
    with k3:
        render_kpi_card("Restricted-Zone Intrusions", str(len(intrusion_alerts)), "Person bounding box entered polygon")

    with st.expander("Configure Crowd Thresholds & Restricted-Zone Polygons", expanded=False):
        selected_cam = st.selectbox(
            "Select Camera to Configure",
            config.CAMERA_IDS,
            format_func=lambda cid: config.CAMERAS[cid].display_name,
        )
        cam_cfg = alert_cfg[selected_cam]
        c_left, c_right = st.columns(2)
        with c_left:
            new_threshold = st.number_input(
                "Max Crowd Threshold (simultaneous people)",
                min_value=1,
                max_value=500,
                value=int(cam_cfg.get("crowd_threshold", 5)),
            )
            zone_enabled = st.checkbox(
                "Enable Restricted-Zone Intrusion Detection",
                value=bool(cam_cfg.get("zone_enabled", True)),
            )
        with c_right:
            zone_norm = st.checkbox(
                "Normalized Coordinates [0.0 – 1.0]",
                value=bool(cam_cfg.get("zone_normalized", True)),
            )
            poly_text = st.text_input(
                "Polygon Vertices (semicolon-separated x,y)",
                value=_format_polygon(cam_cfg.get("restricted_zone", [])),
            )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save Camera Alert Rules", type="primary"):
                try:
                    pts = _parse_polygon_text(poly_text)
                    alert_cfg[selected_cam] = {
                        "crowd_threshold": int(new_threshold),
                        "restricted_zone": pts,
                        "zone_normalized": bool(zone_norm),
                        "zone_enabled": bool(zone_enabled),
                    }
                    save_alert_config(alert_cfg)
                    st.success(f"Saved alert rules for {selected_cam}.")
                except ValueError as exc:
                    st.error(str(exc))
        with b2:
            if st.button("Re-evaluate Alerts on Latest Detections"):
                detections = load_all_latest_detections()
                if not detections:
                    st.warning("No detection results available yet.")
                else:
                    new_events = evaluate_all_and_record(detections, append_history=True)
                    st.success(f"Evaluation complete: {len(new_events)} alert(s) generated.")
                    st.rerun()

    st.subheader("Alert History & Filtering")
    f1, f2, f3 = st.columns([1.0, 1.2, 0.8])
    with f1:
        cam_filter = st.multiselect(
            "Filter by Camera ID",
            options=config.CAMERA_IDS,
            default=config.CAMERA_IDS,
        )
    with f2:
        alert_types = [
            "HIGH CROWD DENSITY ALERT",
            "RESTRICTED ZONE INTRUSION ALERT",
        ]
        type_filter = st.multiselect(
            "Filter by Alert Type",
            options=alert_types,
            default=alert_types,
        )
    with f3:
        st.write("")
        st.write("")
        if st.button("Clear Alert History"):
            clear_alert_history()
            st.success("Alert history cleared.")
            st.rerun()

    filtered: List[Dict[str, Any]] = [
        a
        for a in history
        if a.get("camera_id") in cam_filter and a.get("alert_type") in type_filter
    ]

    if not filtered:
        st.info("No alerts match the selected filters.")
        return

    table_rows = [
        {
            "Camera ID": a.get("camera_id"),
            "Alert Type": a.get("alert_type"),
            "Severity": a.get("severity"),
            "Video Time (s)": a.get("video_timestamp_sec"),
            "Timestamp (UTC)": a.get("timestamp"),
            "Message": a.get("message"),
        }
        for a in filtered
    ]
    render_data_table(table_rows)

    st.markdown("### Latest Alert Feed")
    for item in filtered[:12]:
        badge = status_badge(item.get("severity", "HIGH"))
        st.markdown(
            f"""
            <div class="mv-card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span><strong>{item.get('camera_id')}</strong> — {item.get('alert_type')}</span>
                    {badge}
                </div>
                <div style="margin-top:6px;color:#E2E8F0;">{item.get('message')}</div>
                <div style="margin-top:4px;font-size:0.78rem;color:#94A3B8;">
                    Video t={item.get('video_timestamp_sec', 0)}s | Logged: {item.get('timestamp')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
