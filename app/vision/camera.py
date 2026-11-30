"""One shared camera used by presence detection, enrolment and "what do you see?" snapshots.

Backends (CAMERA_BACKEND=auto tries them in this order):
  picamera2 - keeps the camera open, fast frames (needs `apt install python3-picamera2`)
  rpicam    - spawns rpicam-still per frame (slow, ~1 s; the old robot_main.py approach)
  opencv    - any V4L2 webcam (also handy for laptop development)
"""
from __future__ import annotations

import base64
import logging
import os
import shutil
import subprocess
import tempfile
import threading

import cv2
import numpy as np

from app.config import Settings

log = logging.getLogger("sonku.camera")


def fit_within(w: int, h: int, max_side: int) -> tuple[int, int]:
    """Largest same-aspect size whose longest side is at most max_side (even sides: some drivers need them)."""
    w, h = max(2, int(w)), max(2, int(h))
    if not max_side or max(w, h) <= max_side:
        return w, h
    scale = max_side / max(w, h)
    return max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2)


class Camera:
    def __init__(self, s: Settings):
        self.s = s
        self.backend: str | None = None
        self.fast = False
        self.frame_size: tuple[int, int] | None = None  # actual capture size, once known
        self._cam = None
        self._lock = threading.Lock()
        self._tmp = os.path.join(tempfile.gettempdir(), "sonku_frame.jpg")

    def start(self) -> None:
        order = ["picamera2", "rpicam", "opencv"] if self.s.camera_backend == "auto" else [self.s.camera_backend]
        errors = []
        for name in order:
            try:
                getattr(self, f"_start_{name}")()
                self.backend = name
                w, h = self.frame_size or (self.s.camera_width, self.s.camera_height)
                log.info("camera ready (backend=%s, %dx%d%s)", name, w, h,
                         " high-res" if self.s.camera_high_res else "")
                return
            except Exception as exc:  # try the next backend
                errors.append(f"{name}: {exc}")
        raise RuntimeError("no camera backend worked: " + "; ".join(errors))

    def _start_picamera2(self) -> None:
        from libcamera import Transform  # type: ignore
        from picamera2 import Picamera2  # type: ignore

        cam = Picamera2()
        transform = Transform(hflip=1, vflip=1) if self.s.camera_rotate_180 else Transform()
        size = (self.s.camera_width, self.s.camera_height)
        if self.s.camera_high_res:
            best = self._picamera_best_size(cam)
            if best:
                size = best
                log.info("high-res capture: requesting %dx%d", *size)
        try:
            cfg = cam.create_video_configuration(main={"size": size, "format": "RGB888"}, transform=transform)
            cam.configure(cfg)
        except Exception:
            if size == (self.s.camera_width, self.s.camera_height):
                raise
            log.warning("high-res mode %dx%d rejected, using %dx%d", *size, self.s.camera_width, self.s.camera_height)
            size = (self.s.camera_width, self.s.camera_height)
            cam.configure(cam.create_video_configuration(main={"size": size, "format": "RGB888"}, transform=transform))
        cam.start()
        self._cam = cam
        self.fast = True
        try:
            main = cam.camera_configuration()["main"]["size"]
            self.frame_size = (int(main[0]), int(main[1]))
        except Exception:
            self.frame_size = size

    def _picamera_best_size(self, cam) -> tuple[int, int] | None:
        """Largest sensor mode, clamped to CAMERA_MAX_SIDE. None when the modes cannot be read."""
        try:
            modes = [m["size"] for m in (cam.sensor_modes or []) if m.get("size")]
        except Exception:
            return None
        if not modes:
            return None
        w, h = max(modes, key=lambda s: s[0] * s[1])
        return fit_within(w, h, self.s.camera_max_side)

    def _start_rpicam(self) -> None:
        if not shutil.which("rpicam-still"):
            raise RuntimeError("rpicam-still not found")
        self.fast = False

    def _start_opencv(self) -> None:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("no /dev/video0 device")

        def actual() -> tuple[int, int]:
            return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if self.s.camera_high_res:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)  # ask for the most the webcam can do...
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
            w, h = actual()
            if max(w, h) <= 0:  # driver reports nothing: fall back to the configured size
                w, h = self.s.camera_width, self.s.camera_height
            elif max(w, h) > self.s.camera_max_side:  # ...then clamp to what the Pi can chew
                w, h = fit_within(w, h, self.s.camera_max_side)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                w, h = actual()
            if max(w, h) < max(self.s.camera_width, self.s.camera_height):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.s.camera_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.s.camera_height)
                w, h = actual()
            self.frame_size = (w, h) if max(w, h) > 0 else None
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.s.camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.s.camera_height)
            self.frame_size = actual()
        self._cam = cap
        self.fast = True

    def read(self) -> np.ndarray | None:
        """Return a BGR frame, or None if the camera could not deliver one."""
        with self._lock:
            try:
                if self.backend == "picamera2":
                    return self._cam.capture_array("main")  # "RGB888" is already BGR byte order for OpenCV
                if self.backend == "opencv":
                    ok, frame = self._cam.read()
                    if not ok:
                        return None
                    return cv2.rotate(frame, cv2.ROTATE_180) if self.s.camera_rotate_180 else frame
                if self.backend == "rpicam":
                    cmd = ["rpicam-still", "-n", "-t", "1", "--immediate", "-o", self._tmp]
                    if not self.s.camera_high_res:  # high-res: omit the size and take the sensor default
                        cmd += ["--width", str(self.s.camera_width), "--height", str(self.s.camera_height)]
                    if self.s.camera_rotate_180:
                        cmd += ["--hflip", "--vflip"]
                    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=15)
                    frame = cv2.imread(self._tmp)
                    if frame is not None and self.s.camera_high_res and self.s.camera_max_side:
                        longest = max(frame.shape[:2])
                        if longest > self.s.camera_max_side:
                            w, h = fit_within(frame.shape[1], frame.shape[0], self.s.camera_max_side)
                            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                    if frame is not None:
                        self.frame_size = (frame.shape[1], frame.shape[0])
                    return frame
            except Exception as exc:
                log.warning("frame capture failed: %s", exc)
        return None

    def jpeg(self, frame: np.ndarray | None = None, quality: int = 75, max_side: int = 0) -> bytes | None:
        frame = self.read() if frame is None else frame
        if frame is None:
            return None
        longest = max(frame.shape[:2])
        if max_side and longest > max_side:  # never upscale; only shrink big frames
            scale = max_side / longest
            frame = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def jpeg_b64(self, quality: int = 80) -> str | None:
        data = self.jpeg(quality=quality, max_side=self.s.vision_max_side)
        return base64.b64encode(data).decode() if data else None

    def stop(self) -> None:
        with self._lock:
            try:
                if self.backend == "picamera2" and self._cam:
                    self._cam.stop()
                    self._cam.close()
                elif self.backend == "opencv" and self._cam:
                    self._cam.release()
            except Exception:
                log.exception("camera shutdown error")
            self._cam = None
