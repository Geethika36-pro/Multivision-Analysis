"""Module 2 (Server): Flask Central Video Reception Server.

Receives video files over HTTP from remote laptop clients (or local simulation),
validates camera IDs and video streams, stores files into camera-specific folders,
and returns structured JSON status responses.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from typing import Any, Dict

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

import config
from source.video_upload import (
    VideoValidationError,
    get_all_camera_videos,
    save_uploaded_bytes,
)


def create_app() -> Flask:
    """Create and configure the MultiVision Flask central server application."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH_BYTES

    @app.get("/health")
    def health() -> Any:
        return (
            jsonify(
                {
                    "status": "ok",
                    "service": "MultiVision Central Video Server",
                    "cameras": config.CAMERA_IDS,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            ),
            200,
        )

    @app.get("/cameras")
    def list_cameras() -> Any:
        return (
            jsonify(
                {
                    "status": "ok",
                    "cameras": get_all_camera_videos(),
                }
            ),
            200,
        )

    @app.post("/upload")
    def upload_video() -> Any:
        camera_raw = request.form.get("camera_id") or request.args.get("camera_id")
        if not camera_raw:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": "Missing required field 'camera_id'.",
                    }
                ),
                400,
            )

        try:
            camera_id = config.normalize_camera_id(camera_raw)
        except ValueError as exc:
            return jsonify({"status": "error", "error": str(exc)}), 400

        if "video" not in request.files:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": "Missing multipart file field 'video'.",
                    }
                ),
                400,
            )

        file_storage = request.files["video"]
        original_name = secure_filename(file_storage.filename or "")
        if not original_name:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": "Uploaded file has an empty or invalid filename.",
                    }
                ),
                400,
            )

        try:
            metadata = save_uploaded_bytes(
                filename=original_name,
                file_stream=file_storage,
                camera_id=camera_id,
                replace_existing=True,
            )
        except VideoValidationError as exc:
            return (
                jsonify(
                    {
                        "status": "error",
                        "camera_id": camera_id,
                        "error": str(exc),
                    }
                ),
                400,
            )
        except Exception as exc:  # pragma: no cover - defensive server boundary
            return (
                jsonify(
                    {
                        "status": "error",
                        "camera_id": camera_id,
                        "error": f"Server failed to store video: {exc}",
                    }
                ),
                500,
            )

        return (
            jsonify(
                {
                    "status": "success",
                    "message": f"Video stored for {camera_id}.",
                    "camera_id": camera_id,
                    "metadata": metadata,
                }
            ),
            200,
        )

    @app.errorhandler(413)
    def file_too_large(_err: Any) -> Any:
        limit_mb = config.MAX_CONTENT_LENGTH_BYTES // (1024 * 1024)
        return (
            jsonify(
                {
                    "status": "error",
                    "error": f"Uploaded file exceeds maximum allowed size ({limit_mb} MB).",
                }
            ),
            413,
        )

    @app.errorhandler(404)
    def not_found(_err: Any) -> Any:
        return jsonify({"status": "error", "error": "Endpoint not found."}), 404

    return app


def run_server(host: str = config.FLASK_HOST, port: int = config.FLASK_PORT) -> None:
    """Start the Flask central video reception server."""
    config.ensure_project_directories()
    app = create_app()
    app.run(host=host, port=port, threaded=True, use_reloader=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="MultiVision Flask Central Video Server")
    parser.add_argument("--host", default=config.FLASK_HOST, help="Bind IP address")
    parser.add_argument("--port", type=int, default=config.FLASK_PORT, help="Bind port")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
