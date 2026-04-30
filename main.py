from __future__ import annotations

import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
WEBAPP_DIR = PROJECT_ROOT / "webapp"
FRONTEND_DIR = WEBAPP_DIR / "frontend"

# Make project imports work when running `python main.py` from the repo root.
sys.path.insert(0, str(PROJECT_ROOT))

from webapp.backend.inference import DigitInferencer


HOST = "0.0.0.0"
PORT = 8080

inferencer = DigitInferencer()


class MyRequestHandler(BaseHTTPRequestHandler):
    def _send_response(self, status_code: int = 200, content_type: str = "application/json", body: str | bytes = "{}"):
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        if body:
            self.wfile.write(body if isinstance(body, bytes) else body.encode("utf-8"))

    def do_OPTIONS(self):
        self._send_response(status_code=200)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._serve_static_file("index.html")
            return

        if self.path.startswith("/static/"):
            self._serve_static_file(self.path.removeprefix("/static/"))
            return

        if self.path == "/ping":
            self._send_response(content_type="text/plain", body=f"PONG BY {HOST}:{PORT}")
            return

        # Support both the old path and the new frontend path.
        if self.path in ("/health", "/api/health"):
            self._send_response(body=json.dumps(inferencer.status()))
            return

        self._send_response(status_code=404, body=json.dumps({"error": "Not found"}))

    def _serve_static_file(self, filename: str):
        file_path = FRONTEND_DIR / filename
        if file_path.exists() and file_path.is_file():
            content_type, _ = mimetypes.guess_type(str(file_path))
            if content_type is None:
                content_type = "application/octet-stream"
            with open(file_path, "rb") as f:
                content = f.read()
            self._send_response(status_code=200, content_type=content_type, body=content)
            return

        self._send_response(status_code=404, body=json.dumps({"error": "File not found"}))

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            post_data = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(post_data)

            image_data = data.get("image")
            source = data.get("source", "unknown")

            # Support both the old path and the current frontend path.
            if self.path in ("/predict", "/api/predict"):
                result = inferencer.predict_from_data_url(image_data, source=source)
                self._send_response(body=json.dumps(result))
                return

            if self.path in ("/debug", "/api/debug-preprocess"):
                result = inferencer.debug_from_data_url(image_data, source=source)
                self._send_response(body=json.dumps(result))
                return

            self._send_response(status_code=404, body=json.dumps({"error": "Not found"}))

        except json.JSONDecodeError:
            self._send_response(status_code=400, body=json.dumps({"error": "Invalid JSON"}))
        except ValueError as exc:
            self._send_response(status_code=400, body=json.dumps({"error": str(exc)}))
        except RuntimeError as exc:
            self._send_response(status_code=503, body=json.dumps({"error": str(exc)}))
        except Exception as exc:
            self._send_response(status_code=500, body=json.dumps({"error": str(exc)}))

    def log_message(self, format, *args):
        # Keep the service logs focused on explicit startup/runtime messages.
        return


if __name__ == "__main__":
    server_address = (HOST, PORT)
    httpd = HTTPServer(server_address, MyRequestHandler)
    print(f"Starting digit recognizer server on {HOST}:{PORT}")
    print(f"Model ready: {inferencer.is_ready}")
    print(f"Device: {inferencer.device}")
    print(f"Checkpoints loaded: {len(inferencer.checkpoints)}")
    print(f"Frontend directory: {FRONTEND_DIR}")
    httpd.serve_forever()
