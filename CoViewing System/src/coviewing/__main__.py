"""Run the local camera-to-Live2D Happy controller."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from statistics import median

from .calibration_control import CalibrationControl
from .emonet_runner import EmoNetRunner
from .expression_window import ExpressionWindow
from .happy_detector import BayesianHappyDetector, MotionWindow, happy_margin
from .viewer_control import ViewerControl


def _path(root: Path, value: str) -> Path:
    return (root / value).resolve()


class LatestCamera:
    def __init__(self, capture) -> None:
        self.capture, self.condition, self.frame, self.sequence, self.closed = capture, threading.Condition(), None, 0, False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self.closed:
            ok, frame = self.capture.read()
            if ok:
                with self.condition:
                    self.frame, self.sequence = frame, self.sequence + 1
                    self.condition.notify()

    def next(self, previous: int, timeout: float = 0.1):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.sequence > previous, timeout)
            return self.sequence, self.frame if self.sequence > previous else None

    def close(self) -> None:
        self.closed = True
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=1.0)
        self.capture.release()


def _viewer_call(viewer: ViewerControl, command, log=None) -> bool:
    try:
        command()
    except (OSError, TimeoutError, viewer.client.ViewerError) as error:
        print(f"Viewer命令を再試行します: {error}", file=sys.stderr)
        if log:
            log(event="viewer_error", error=str(error))
        return False
    return True


def _block_medians(samples: list[tuple[float, float]], seconds: float) -> list[float]:
    if not samples or seconds <= 0:
        return []
    start = samples[0][0]
    blocks: dict[int, list[float]] = {}
    for timestamp, value in samples:
        blocks.setdefault(int((timestamp - start) / seconds), []).append(value)
    return [median(values) for _, values in sorted(blocks.items())]


def _motion_log(result, enabled: bool = True) -> dict:
    if result is None:
        return {"motion_enabled": enabled, "motion_state": "PAUSED" if enabled else "DISABLED"}
    return {
        "motion_enabled": True,
        "tail_probability": result.tail_probability,
        "baseline_location": result.baseline_location,
        "baseline_scale": result.baseline_scale,
        "bayes_ok": result.bayes_ok,
        "absolute_ok": result.absolute_ok,
        "relative_ok": result.relative_ok,
        "candidate": result.candidate,
        "candidate_duration": result.candidate_duration,
        "reset_duration": result.reset_duration,
        "cooldown_remaining": result.cooldown_remaining,
        "motion_state": result.motion_state,
    }


def _calibrate(camera, runner, sequence: int, settings: dict, log_event, duration: float, control: CalibrationControl | None = None) -> tuple[int, list[float], float]:
    print(f"Neutralな表情を保ってください。{duration:g}秒のキャリブレーションを開始します。")
    samples, attempts, detected = [], 0, 0
    started_at = time.monotonic()
    deadline = started_at + max(20.0, duration)
    blocks = []
    if control:
        control.update(phase="calibrating", calibration_active=True, calibration_duration_seconds=duration, calibration_sample_count=0)
    while time.monotonic() < deadline:
        sequence, frame = camera.next(sequence)
        started = time.monotonic()
        prediction = runner.predict(frame) if frame is not None else None
        now = time.monotonic()
        attempts += 1
        if prediction:
            probabilities, _, _ = prediction
            samples.append((now, happy_margin(probabilities[1], probabilities[0])))
            detected += 1
        blocks = _block_medians(samples, settings["calibration_block_seconds"])
        face_ratio = detected / attempts
        log_event(event="calibration", face_detected=bool(prediction), inference_seconds=now - started, calibration_sample_count=len(blocks), face_detection_ratio=face_ratio)
        if control:
            control.update(calibration_sample_count=len(blocks), face_detection_ratio=face_ratio)
        valid = len(blocks) >= settings["min_calibration_blocks"] and face_ratio >= settings["min_face_detection_ratio"]
        if (now - started_at >= duration and valid) or (control and control.stop_requested()):
            break
    return sequence, blocks, detected / attempts


def _simulate(viewer: ViewerControl, detector: BayesianHappyDetector, seconds: float) -> None:
    """Exercise the EmoNet-output-to-Viewer path without a camera or model."""
    last_expression = None
    pending_motion = False
    samples = [(0.02, False)] * 20 + [(0.90, True)] * 4 + [(0.02, False)] * 5
    now, interval = 0.0, max(seconds / len(samples), 0.2)
    for happy_score, is_happy in samples:
        expression = "happy" if is_happy else "default"
        if expression != last_expression:
            if _viewer_call(viewer, lambda: viewer.set_expression(viewer.happy_expression if is_happy else "default")):
                last_expression = expression
        margin = happy_margin(happy_score, 1.0 - happy_score)
        if detector.update(margin, 1.0 if is_happy else 0.0, now=now).triggered:
            pending_motion = True
        if pending_motion and _viewer_call(viewer, viewer.play_happy_motion):
            pending_motion = False
        now += interval
        time.sleep(seconds / len(samples))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--camera-index", type=int, help="config.jsonのcamera_indexを一時的に上書きする")
    parser.add_argument("--check", action="store_true", help="カメラ、EmoNet、Viewer設定を検証して終了する")
    parser.add_argument("--log", action="store_true", help="この起動だけ数値ログを保存する")
    parser.add_argument("--control-port", type=int, help="外部キャリブレーション制御用のlocalhostポート。0で無効")
    parser.add_argument("--simulate", action="store_true", help="camera/EmoNetの代わりに疑似推定値をViewerへ送る")
    parser.add_argument("--simulate-seconds", type=float, default=12.0, help="疑似デモの再生時間（秒）")
    args = parser.parse_args()
    if args.simulate and args.simulate_seconds <= 0:
        parser.error("--simulate-seconds は0より大きくしてください")
    if args.check and args.simulate:
        parser.error("--check と --simulate は同時に指定できません")
    config_path = Path(args.config).resolve()
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        root = config_path.parent
        emonet_config, viewer_config = config["emonet"], config["viewer"]
        camera_index = config["camera_index"] if args.camera_index is None else args.camera_index
        viewer = ViewerControl(_path(root, viewer_config["client"]), _path(root, viewer_config["executable"]), viewer_config["model"], viewer_config["happy_expression"], viewer_config["happy_motion"])
        viewer.connect_and_validate()
        settings = config["happy_detection"]
        detector = BayesianHappyDetector(
            significance=settings["significance"],
            margin_on=settings["margin_on"],
            happy_ratio_on=settings["happy_ratio_on"],
            delta_min=settings["delta_min"],
            on_duration_seconds=settings["on_duration_seconds"],
            reset_margin=settings["reset_margin"],
            reset_duration_seconds=settings["reset_duration_seconds"],
            cooldown_seconds=settings["cooldown_seconds"],
            baseline_scale_floor=settings["baseline_scale_floor"],
        )
        if args.simulate:
            detector.fit([happy_margin(0.02, 0.98)] * settings["min_calibration_blocks"])
            print("疑似EmoNet出力をViewerへ送信します。")
            _simulate(viewer, detector, args.simulate_seconds)
            print("疑似統合検証が完了しました。")
            return 0
        runner = EmoNetRunner(_path(root, emonet_config["root"]), _path(root, emonet_config["weights"]), emonet_config["classes"], emonet_config["device"])
        import cv2
        capture = cv2.VideoCapture(camera_index)
        if not capture.isOpened():
            raise RuntimeError(f"cannot open camera index {camera_index}")
        if args.check:
            capture.release()
            print(f"確認成功: camera={camera_index}, EmoNet, Live2D Viewer")
            return 0
        camera = LatestCamera(capture)
        log_file = None
        if args.log or config["logging"]["enabled"]:
            logs = root / "logs"
            logs.mkdir(exist_ok=True)
            log_file = (logs / f"coviewing-{datetime.now():%Y%m%d-%H%M%S}.log").open("x", encoding="utf-8")
        def log_event(**values):
            if log_file:
                log_file.write(json.dumps({"time": datetime.now().isoformat(), **values}, ensure_ascii=False) + "\n")
                log_file.flush()
        control_port = config.get("integration", {}).get("control_port", 0) if args.control_port is None else args.control_port
        control = CalibrationControl(control_port) if control_port else None
        if control:
            control.start()
            print(f"外部キャリブレーション制御: http://127.0.0.1:{control.port}")
        sequence = 0
        sequence, blocks, face_ratio = _calibrate(camera, runner, sequence, settings, log_event, settings["calibration_duration_seconds"], control)
        motion_enabled = len(blocks) >= settings["min_calibration_blocks"] and face_ratio >= settings["min_face_detection_ratio"]
        if motion_enabled:
            detector.fit(blocks)
        else:
            print("キャリブレーション不足のため、Happyモーションを無効にして開始します。", file=sys.stderr)
        if control:
            control.update(phase="running", calibration_active=False, motion_enabled=motion_enabled)
        print("開始しました。Ctrl+Cで終了します。")
        last_expression, pending_motion = None, False
        window, motion_window, last_face = ExpressionWindow(), MotionWindow(settings["motion_smooth_seconds"]), time.monotonic()
        while True:
            requested_duration = control.next_duration() if control else None
            if requested_duration is not None:
                sequence, blocks, face_ratio = _calibrate(camera, runner, sequence, settings, log_event, requested_duration, control)
                if len(blocks) >= settings["min_calibration_blocks"] and face_ratio >= settings["min_face_detection_ratio"]:
                    detector.fit(blocks)
                    motion_enabled = True
                else:
                    print("外部キャリブレーションは不足のため適用しませんでした。", file=sys.stderr)
                control.update(phase="running", calibration_active=False, motion_enabled=motion_enabled)
            sequence, frame = camera.next(sequence)
            started = time.monotonic()
            prediction = runner.predict(frame) if frame is not None else None
            now = time.monotonic()
            if prediction is None:
                reset = now - last_face >= 0.5
                motion_window.clear()
                detector.pause()
                if reset:
                    window.clear()
                if reset and last_expression != "default":
                    if _viewer_call(viewer, lambda: viewer.set_expression("default"), log_event):
                        last_expression = "default"
                log_event(event="prediction", face_detected=False, inference_seconds=now - started, inference_fps=window.fps(now), face_lost_reset=reset, applied_expression=last_expression or "default", **_motion_log(None, motion_enabled))
            else:
                probabilities, valence, arousal = prediction
                last_face = now
                maximum = max(range(len(probabilities)), key=probabilities.__getitem__)
                window.add(now, maximum)
                expression = window.majority(now, last_expression or "default")
                if last_expression is None or expression != last_expression:
                    if _viewer_call(viewer, lambda: viewer.set_expression(viewer.happy_expression if expression == "happy" else "default"), log_event):
                        last_expression = expression
                margin = happy_margin(probabilities[1], probabilities[0])
                result = None
                margin_smooth = happy_ratio = None
                if motion_enabled:
                    motion_window.add(now, margin, maximum)
                    margin_smooth, happy_ratio = motion_window.features(now)
                    result = detector.update(margin_smooth, happy_ratio, now)
                    if result.triggered:
                        pending_motion = True
                    if pending_motion and _viewer_call(viewer, viewer.play_happy_motion, log_event):
                        pending_motion = False
                log_event(event="prediction", face_detected=True, inference_seconds=now - started, inference_fps=window.fps(now), max_expression=maximum, max_probability=probabilities[maximum], prob_happy=probabilities[1], prob_neutral=probabilities[0], margin=margin, margin_smooth=margin_smooth, happy_ratio=happy_ratio, majority_expression=expression, applied_expression=last_expression or "default", motion_triggered=bool(result and result.triggered), valence=valence, arousal=arousal, **_motion_log(result))
    except KeyboardInterrupt:
        return 0
    except (KeyError, OSError, RuntimeError, ValueError, ImportError, json.JSONDecodeError) as error:
        print(f"開始できません: {error}", file=sys.stderr)
        return 1
    finally:
        if "camera" in locals():
            camera.close()
        if "control" in locals() and control:
            control.close()
        if "viewer" in locals():
            try:
                viewer.close()
            except Exception as error:
                print(f"終了処理に失敗しました: {error}", file=sys.stderr)
        if "log_file" in locals() and log_file:
            log_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
