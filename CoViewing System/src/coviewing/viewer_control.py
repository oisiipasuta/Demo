"""Adapter for the Viewer-supplied Python client."""

from __future__ import annotations

import importlib.util
from pathlib import Path


class ViewerControl:
    def __init__(self, client_path: Path, executable: Path, model: str, happy_expression: str, happy_motion: dict) -> None:
        if not client_path.is_file() or not executable.is_file():
            raise FileNotFoundError(f"Viewer files not found: {client_path}, {executable}")
        spec = importlib.util.spec_from_file_location("coviewing_viewer", client_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load Viewer client: {client_path}")
        self.client = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.client)
        self.executable, self.model = executable, model
        self.happy_expression, self.happy_motion = happy_expression, happy_motion
        self.started_here = False
        self.expression = None

    def connect_and_validate(self) -> None:
        self.started_here = self.client.ensure_viewer(self.executable) is not None
        if self.client.get_status()["model"] != self.model:
            self.client.load_model(self.model)
        if self.happy_expression not in self.client.list_expressions():
            raise ValueError(f"Happy expression not available: {self.happy_expression}")
        if not any(
            motion.get("group") == self.happy_motion["group"]
            and motion.get("index") == self.happy_motion["index"]
            for motion in self.client.list_motions()
        ):
            raise ValueError(f"Happy motion not available: {self.happy_motion}")

    def set_expression(self, name: str) -> None:
        if name != self.expression:
            self.client.set_expression(name)
            self.expression = name

    def play_happy_motion(self) -> None:
        self.client.set_motion(self.happy_motion["group"], self.happy_motion["index"])

    def close(self) -> None:
        try:
            self.set_expression("default")
        finally:
            if self.started_here:
                self.client.stop_viewer()
