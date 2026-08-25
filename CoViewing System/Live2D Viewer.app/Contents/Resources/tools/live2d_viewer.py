"""Python client for the Live2D Viewer local API."""

from __future__ import annotations

import json
import math
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


HOST = "127.0.0.1"
PORT = 47831
MAX_MESSAGE_SIZE = 1024 * 1024
STATUS_FIELDS = ("model", "expression", "scale", "fps", "position", "visible")
_started_process: subprocess.Popen[bytes] | None = None


class ViewerError(RuntimeError):
    """Raised when Live2D Viewer rejects a command or cannot be reached."""


def _receive_all(connection: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = connection.recv(size - len(chunks))
        if not chunk:
            raise ViewerError("Live2D Viewerとの接続が切断されました")
        chunks.extend(chunk)
    return bytes(chunks)


def _request(command: str, *, timeout: float = 2.0, **args: Any) -> Any:
    # CubismJson requires a newline after a number immediately before } or ].
    payload = json.dumps(
        {"command": command, "args": args}, ensure_ascii=False, indent=2
    ).encode("utf-8")
    if len(payload) > MAX_MESSAGE_SIZE:
        raise ValueError("APIリクエストが大きすぎます")

    with socket.create_connection((HOST, PORT), timeout=timeout) as connection:
        connection.sendall(struct.pack("!I", len(payload)) + payload)
        size = struct.unpack("!I", _receive_all(connection, 4))[0]
        if size > MAX_MESSAGE_SIZE:
            raise ViewerError("Live2D Viewerからの応答が大きすぎます")
        response = json.loads(_receive_all(connection, size).decode("utf-8"))

    if not response.get("ok"):
        raise ViewerError(response.get("error", "Live2D Viewerがコマンドを拒否しました"))
    return response.get("result")


def is_running() -> bool:
    """Return True when a responsive Live2D Viewer instance exists."""
    try:
        return _request("ping", timeout=0.2) == "pong"
    except (OSError, ValueError, ViewerError):
        return False


def _default_executable() -> Path:
    root = Path(__file__).resolve().parents[1]
    bundled = root.parent / "MacOS" / "Live2D Viewer"
    if sys.platform == "darwin" and bundled.is_file():
        return bundled
    mac_release = root / "macOS" / "release" / "Live2D Viewer.app" / "Contents" / "MacOS" / "Live2D Viewer"
    if sys.platform == "darwin" and mac_release.is_file():
        return mac_release
    release = root / "Live2D Viewer.exe"
    return release if release.is_file() else root / "build" / "Debug" / "Live2D Viewer.exe"


def start_viewer(
    executable: str | Path | None = None, *, timeout: float = 10.0
) -> subprocess.Popen[bytes] | None:
    """Start Live2D Viewer and wait until its API becomes responsive."""
    global _started_process
    if is_running():
        return None
    path = Path(executable) if executable is not None else _default_executable()
    if not path.is_file():
        raise FileNotFoundError(path)

    process = subprocess.Popen([path], cwd=path.parent)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_running():
            _started_process = process
            return process
        if process.poll() is not None:
            raise ViewerError(
                f"Live2D Viewerが起動中に終了しました: exit code {process.returncode}"
            )
        time.sleep(0.05)
    process.terminate()
    raise TimeoutError("Live2D Viewerの起動待ちがタイムアウトしました")


def ensure_viewer(
    executable: str | Path | None = None, *, timeout: float = 10.0
) -> subprocess.Popen[bytes] | None:
    """Keep the running viewer, or start one and wait until it is ready."""
    return None if is_running() else start_viewer(executable, timeout=timeout)


def stop_viewer(*, timeout: float = 5.0) -> None:
    """Ask the running viewer to save its state and exit."""
    global _started_process
    if not is_running():
        if _started_process is not None:
            _started_process.wait(timeout=timeout)
            _started_process = None
        return
    _request("stop")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not is_running():
            if _started_process is not None:
                _started_process.wait(timeout=max(0.0, deadline - time.monotonic()))
                _started_process = None
            return
        time.sleep(0.05)
    raise TimeoutError("Live2D Viewerの終了待ちがタイムアウトしました")


def get_status(*fields: str) -> dict[str, Any]:
    """Return all status fields, or only the requested fields."""
    invalid = set(fields) - set(STATUS_FIELDS)
    if invalid:
        raise ValueError(f"不明な状態項目です: {', '.join(sorted(invalid))}")
    status = _request("get_status")
    return status if not fields else {field: status[field] for field in fields}


def list_models() -> list[str]:
    return _request("list_models")


def load_model(model: str) -> str:
    return _request("load_model", model=model)


def list_expressions() -> list[str]:
    return _request("list_expressions")


def set_expression(name: str) -> str:
    return _request("set_expression", name=name)


def list_motions() -> list[dict[str, Any]]:
    return _request("list_motions")


def set_motion(group: str, index: int) -> None:
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("indexは0以上の整数で指定してください")
    _request("set_motion", group=group, index=index)


def set_scale(scale: float) -> float:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise TypeError("scaleは数値で指定してください")
    if not math.isfinite(scale):
        raise ValueError("scaleは有限の数値で指定してください")
    return _request("set_scale", scale=scale)


def get_scale() -> float:
    return _request("get_scale")


def set_position(x: int, y: int) -> dict[str, int]:
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (x, y)):
        raise ValueError("xとyは整数で指定してください")
    return _request("set_position", x=x, y=y)


def get_position() -> dict[str, int]:
    return _request("get_position")


def show() -> bool:
    return _request("show")


def hide() -> bool:
    return _request("hide")


def toggle_visibility() -> bool:
    return _request("toggle_visibility")
