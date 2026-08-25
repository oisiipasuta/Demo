"""Load the configured external EmoNet checkout without modifying it."""

from __future__ import annotations

import sys
from pathlib import Path


class EmoNetRunner:
    def __init__(self, root: Path, weights: Path, classes: int, device: str) -> None:
        import cv2
        import numpy as np
        import torch

        if not root.is_dir() or not weights.is_file():
            raise FileNotFoundError(f"EmoNet files not found: {root}, {weights}")
        sys.path.insert(0, str(root))
        from emonet.models import EmoNet
        from face_alignment.detection.sfd.sfd_detector import SFDDetector

        self.cv2, self.np, self.torch = cv2, np, torch
        self.device = "cuda:0" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        state = torch.load(str(weights), map_location="cpu")
        state = {key.removeprefix("module."): value for key, value in state.items()}
        self.model = EmoNet(n_expression=classes).to(self.device)
        self.model.load_state_dict(state, strict=False)
        self.model.eval()
        self.detector = SFDDetector(self.device)

    def predict(self, frame_bgr):
        with self.torch.no_grad():
            faces = self.detector.detect_from_image(frame_bgr)
        if len(faces) == 0:
            return None
        x1, y1, x2, y2 = self.np.array(max(faces, key=lambda face: (face[2] - face[0]) * (face[3] - face[1]))).astype(int)[:4]
        height, width = frame_bgr.shape[:2]
        x1, x2, y1, y2 = max(0, x1), min(width, x2), max(0, y1), min(height, y2)
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        rgb = self.cv2.cvtColor(self.cv2.resize(crop, (256, 256)), self.cv2.COLOR_BGR2RGB)
        image = self.torch.tensor(rgb, dtype=self.torch.float32).permute(2, 0, 1).to(self.device) / 255.0
        with self.torch.no_grad():
            result = self.model(image.unsqueeze(0))
            probabilities = self.torch.softmax(result["expression"], dim=1)[0].cpu().tolist()
        return probabilities, float(result["valence"][0]), float(result["arousal"][0])
