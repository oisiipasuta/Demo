"""Optional localhost control endpoint for calibration."""

from __future__ import annotations

import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import isfinite


class CalibrationControl:
    def __init__(self, port: int) -> None:
        if not 0 <= port <= 65535:
            raise ValueError("control port must be between 0 and 65535")
        self._commands: queue.SimpleQueue[float] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._status = {"phase": "starting", "calibration_active": False, "motion_enabled": False}
        control = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args) -> None:
                pass

            def _send(self, status: int, body: dict) -> None:
                payload = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                if self.path == "/status":
                    self._send(200, control.status())
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                if self.path in ("/calibration/stop", "/calibration/end"):
                    accepted = control.request_stop()
                    self._send(202 if accepted else 409, {"accepted": accepted})
                    return
                if self.path != "/calibration/start":
                    self._send(404, {"error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length or 0) or b"{}")
                    duration = float(body.get("duration_seconds", 5.0))
                    if duration <= 0 or not isfinite(duration):
                        raise ValueError
                except (ValueError, json.JSONDecodeError):
                    self._send(400, {"error": "duration_seconds must be positive"})
                    return
                control._commands.put(duration)
                self._send(202, {"accepted": True, "duration_seconds": duration})

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=1.0)

    def next_duration(self) -> float | None:
        try:
            return self._commands.get_nowait()
        except queue.Empty:
            return None

    def stop_requested(self) -> bool:
        if not self._stop.is_set():
            return False
        self._stop.clear()
        return True

    def request_stop(self) -> bool:
        with self._lock:
            if not self._status["calibration_active"]:
                return False
        self._stop.set()
        return True

    def update(self, **values) -> None:
        with self._lock:
            self._status.update(values)

    def status(self) -> dict:
        with self._lock:
            return dict(self._status)
