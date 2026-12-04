"""Module 2 (Client): Distributed Video Upload Client and Local Simulator.

Allows source laptops on a Wi-Fi/LAN network to upload recorded camera videos
to the central Flask server, and provides a local simulation helper for testing
all four camera uploads on a single machine.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

import config
from source.video_upload import is_supported_extension


def build_server_url(server_ip: str, port: int, endpoint: str = "") -> str:
    """Construct an HTTP URL for the central MultiVision Flask server."""
    base = server_ip.strip()
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    base = base.rstrip("/")
    endpoint = endpoint.lstrip("/")
    return f"{base}:{port}/{endpoint}" if endpoint else f"{base}:{port}"


def check_server_health(
    server_ip: str = config.CLIENT_SERVER_IP,
    port: int = config.CLIENT_SERVER_PORT,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Check whether the central Flask server is reachable and healthy."""
    url = build_server_url(server_ip, port, "health")
    try:
        resp = requests.get(url, timeout=timeout)
        payload = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        return {
            "reachable": resp.status_code == 200,
            "status_code": resp.status_code,
            "url": url,
            "payload": payload,
        }
    except requests.RequestException as exc:
        return {
            "reachable": False,
            "status_code": None,
            "url": url,
            "error": str(exc),
        }


def upload_video_to_server(
    video_path: str | Path,
    camera_id: str,
    server_ip: str = config.CLIENT_SERVER_IP,
    port: int = config.CLIENT_SERVER_PORT,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """Upload a local video file to the central Flask server for a camera ID."""
    try:
        canonical = config.normalize_camera_id(camera_id)
    except ValueError as exc:
        return {
            "success": False,
            "camera_id": str(camera_id),
            "status_code": None,
            "message": str(exc),
        }

    path = Path(video_path)
    if not path.exists() or not path.is_file():
        return {
            "success": False,
            "camera_id": canonical,
            "status_code": None,
            "message": f"Local video file not found: {path}",
        }

    if not is_supported_extension(path.name):
        return {
            "success": False,
            "camera_id": canonical,
            "status_code": None,
            "message": f"Unsupported file format: {path.suffix}",
        }

    url = build_server_url(server_ip, port, "upload")
    try:
        with path.open("rb") as f:
            files = {"video": (path.name, f, "application/octet-stream")}
            data = {"camera_id": canonical}
            resp = requests.post(url, data=data, files=files, timeout=timeout)

        try:
            body = resp.json()
        except ValueError:
            body = {"error": resp.text}

        if resp.status_code == 200 and body.get("status") == "success":
            return {
                "success": True,
                "camera_id": canonical,
                "status_code": resp.status_code,
                "message": body.get("message", "Upload successful"),
                "metadata": body.get("metadata"),
            }

        return {
            "success": False,
            "camera_id": canonical,
            "status_code": resp.status_code,
            "message": body.get("error", f"Upload failed with HTTP {resp.status_code}"),
        }
    except requests.ConnectionError as exc:
        return {
            "success": False,
            "camera_id": canonical,
            "status_code": None,
            "message": f"Connection error reaching {url}: {exc}",
        }
    except requests.Timeout:
        return {
            "success": False,
            "camera_id": canonical,
            "status_code": None,
            "message": f"Upload timed out after {timeout}s reaching {url}",
        }
    except requests.RequestException as exc:
        return {
            "success": False,
            "camera_id": canonical,
            "status_code": None,
            "message": f"Network request error: {exc}",
        }


def simulate_multi_laptop_upload(
    camera_video_map: Dict[str, str | Path],
    server_ip: str = config.CLIENT_SERVER_IP,
    port: int = config.CLIENT_SERVER_PORT,
    concurrent: bool = True,
) -> List[Dict[str, Any]]:
    """Simulate multiple camera laptops uploading videos to the central server.

    Args:
        camera_video_map: Mapping of camera_id -> local video file path.
        server_ip: Central Flask server IP address.
        port: Central Flask server port.
        concurrent: If True, uploads concurrently using threads (like 4 separate laptops).
    """
    if not camera_video_map:
        return []

    results: List[Dict[str, Any]] = []
    if concurrent and len(camera_video_map) > 1:
        with ThreadPoolExecutor(max_workers=len(camera_video_map)) as pool:
            futures = {
                pool.submit(upload_video_to_server, path, cid, server_ip, port): cid
                for cid, path in camera_video_map.items()
            }
            for future in as_completed(futures):
                results.append(future.result())
    else:
        for cid, path in camera_video_map.items():
            results.append(upload_video_to_server(path, cid, server_ip, port))

    order = {cid: idx for idx, cid in enumerate(config.CAMERA_IDS)}
    results.sort(key=lambda item: order.get(item.get("camera_id", ""), 99))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="MultiVision Camera Video Upload Client")
    parser.add_argument("--host", default=config.CLIENT_SERVER_IP, help="Central Flask server IP")
    parser.add_argument("--port", type=int, default=config.CLIENT_SERVER_PORT, help="Server port")
    parser.add_argument("--camera", help="Camera ID (e.g. Camera_1)")
    parser.add_argument("--video", help="Path to video file")
    parser.add_argument(
        "--simulate",
        nargs="+",
        metavar="CAM=PATH",
        help="Simulate multiple laptops: Camera_1=a.mp4 Camera_2=b.mp4 ...",
    )
    args = parser.parse_args()

    if args.simulate:
        mapping: Dict[str, str] = {}
        for pair in args.simulate:
            if "=" not in pair:
                raise SystemExit(f"Invalid --simulate entry '{pair}'. Use Camera_1=path.mp4")
            cam, path = pair.split("=", 1)
            mapping[cam.strip()] = path.strip()
        outcomes = simulate_multi_laptop_upload(mapping, server_ip=args.host, port=args.port)
        for item in outcomes:
            print(item)
        return

    if not args.camera or not args.video:
        parser.error("Provide --camera and --video, or use --simulate.")

    outcome = upload_video_to_server(args.video, args.camera, server_ip=args.host, port=args.port)
    print(outcome)


if __name__ == "__main__":
    main()
