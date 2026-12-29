"""Real USB/UVC stereo (SxS / dual-camera) and mono camera capture streamer for Robot Vision V3.

Supports standard embedded & desktop USB/UVC stereo modules:
  1. ``sxs``  (default): single hardware-synchronized Side-by-Side UVC stream (e.g. 1280x480 / 2560x720)
  2. ``dual`` : two separate UVC camera indices packed horizontally into SxS
  3. ``mono`` : single standard webcam fallback (``layout="mono"``)

Example:
    python -m edge_sender.uvc_camera \\
        --url ws://127.0.0.1:8780 --robot robot_a \\
        --camera-index 0 --layout sxs --width 1280 --height 480 --fps 15 --token <TOKEN>
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
import os
import time
from typing import Any, Callable, Literal, Protocol

import numpy as np

from edge_sender.stereo_sxs import pack_sxs_stereo
from edge_sender.ws_client import EdgeVisionWsClient
from vision_v3.contracts.messages import EmbeddedTelemetry, StereoFrameMeta

try:
    import cv2 as _cv2
except Exception:  # pragma: no cover
    _cv2 = None  # type: ignore[assignment]


CameraLayout = Literal["sxs", "dual", "mono"]


class CameraFrameSource(Protocol):
    """Minimal frame-source protocol enabling offline testing without physical USB cameras."""

    def open(self) -> None: ...

    def read_frame(self) -> tuple[np.ndarray, Literal["sxs", "mono"]] | None: ...

    def close(self) -> None: ...


def fit(bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Shrink a picture into ``width`` x ``height``, or an upright one into ``height`` x ``width``.

    Its proportions stay as they are: a stretched face gives a wrong distance and is not recognised.
    """
    h, w = bgr.shape[:2]
    if h > w:
        width, height = height, width
    scale = min(1.0, width / w, height / h)
    size = max(2, round(w * scale / 2) * 2), max(2, round(h * scale / 2) * 2)  # encoders need even numbers
    return bgr if size == (w, h) else _cv2.resize(bgr, size, interpolation=_cv2.INTER_AREA)


class OpenCvUvcSource:
    """OpenCV VideoCapture source for SxS stereo, dual-UVC stereo, or mono UVC cameras."""

    def __init__(
        self,
        *,
        camera_index: int | str = 0,
        right_camera_index: int | str | None = None,
        layout: CameraLayout = "mono",
        width: int = 1280,
        height: int = 720,
        fps: float = 15.0,
        fourcc: str = "MJPG",
        swap_eyes: bool = False,
    ) -> None:
        self.camera_index = camera_index
        self.right_camera_index = right_camera_index
        self.layout: CameraLayout = layout
        self.width = max(64, int(width))
        self.height = max(64, int(height))
        self.fps = max(1.0, float(fps))
        self.fourcc = fourcc
        self.swap_eyes = swap_eyes
        self._cap_left: Any = None
        self._cap_right: Any = None

    def _open_one(self, idx: int | str, w: int, h: int) -> Any:
        if _cv2 is None:
            raise RuntimeError("opencv-python-headless is required for OpenCvUvcSource")
        cap = _cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open UVC camera source: {idx!r}")
        if self.fourcc and len(self.fourcc) == 4:
            cap.set(_cv2.CAP_PROP_FOURCC, _cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(_cv2.CAP_PROP_FRAME_WIDTH, float(w))
        cap.set(_cv2.CAP_PROP_FRAME_HEIGHT, float(h))
        cap.set(_cv2.CAP_PROP_FPS, float(self.fps))
        return cap

    def open(self) -> None:
        self.close()
        if self.layout == "dual":
            if self.right_camera_index is None:
                raise ValueError("right_camera_index is required when layout='dual'")
            eye_w = max(64, self.width // 2)
            self._cap_left = self._open_one(self.camera_index, eye_w, self.height)
            self._cap_right = self._open_one(self.right_camera_index, eye_w, self.height)
        else:
            self._cap_left = self._open_one(self.camera_index, self.width, self.height)

    def _ensure_target_size(self, bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """For stereo only: the calibration belongs to exactly this size."""
        if _cv2 is None or (bgr.shape[1] == target_w and bgr.shape[0] == target_h):
            return bgr
        return _cv2.resize(bgr, (target_w, target_h), interpolation=_cv2.INTER_LINEAR)

    def read_frame(self) -> tuple[np.ndarray, Literal["sxs", "mono"]] | None:
        if self._cap_left is None:
            self.open()
        if self.layout == "dual":
            assert self._cap_left is not None and self._cap_right is not None
            # Grab both before retrieving to minimize inter-eye software skew
            ok_l = self._cap_left.grab()
            ok_r = self._cap_right.grab()
            if not (ok_l and ok_r):
                return None
            ret_l, frame_l = self._cap_left.retrieve()
            ret_r, frame_r = self._cap_right.retrieve()
            if not (ret_l and ret_r) or frame_l is None or frame_r is None:
                return None
            eye_w = max(64, self.width // 2)
            frame_l = self._ensure_target_size(frame_l, eye_w, self.height)
            frame_r = self._ensure_target_size(frame_r, eye_w, self.height)
            if self.swap_eyes:
                frame_l, frame_r = frame_r, frame_l
            return pack_sxs_stereo(frame_l, frame_r), "sxs"

        assert self._cap_left is not None
        ok, frame = self._cap_left.read()
        if not ok or frame is None or frame.size == 0:
            return None
        if self.layout == "sxs":
            frame = self._ensure_target_size(frame, self.width, self.height)
            if frame.shape[1] % 2 != 0:
                frame = frame[:, :-1]
            if self.swap_eyes:
                half = frame.shape[1] // 2
                frame = np.ascontiguousarray(np.concatenate([frame[:, half:], frame[:, :half]], axis=1))
            return frame, "sxs"
        return fit(frame, self.width, self.height), "mono"

    def close(self) -> None:
        for attr in ("_cap_left", "_cap_right"):
            cap = getattr(self, attr, None)
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
                setattr(self, attr, None)


@dataclass
class UvcStreamReport:
    robot_id: str
    frames_captured: int = 0
    frames_sent: int = 0
    camera_read_failures: int = 0
    camera_reopens: int = 0
    gaze_received: int = 0
    feedback_received: int = 0
    wall_s: float = 0.0


class StereoCameraStreamer:
    """Async camera-to-gateway streamer with FPS pacing, USB glitch recovery, and WS auto-reconnect."""

    def __init__(
        self,
        source: CameraFrameSource,
        client: EdgeVisionWsClient,
        *,
        target_fps: float = 15.0,
        telemetry_provider: Callable[[int], EmbeddedTelemetry | None] | None = None,
        max_consecutive_read_errors: int = 10,
        reopen_delay_s: float = 0.5,
    ) -> None:
        self.source = source
        self.client = client
        self.target_fps = max(0.5, float(target_fps))
        self.telemetry_provider = telemetry_provider
        self.max_consecutive_read_errors = max(1, int(max_consecutive_read_errors))
        self.reopen_delay_s = max(0.05, float(reopen_delay_s))

    async def run(
        self,
        *,
        max_frames: int | None = None,
        max_duration_s: float | None = None,
    ) -> UvcStreamReport:
        report = UvcStreamReport(robot_id=self.client.robot_id)
        interval_s = 1.0 / self.target_fps
        frame_id = 0
        consecutive_errs = 0
        t_start = time.perf_counter()

        await asyncio.to_thread(self.source.open)
        try:
            while True:
                if max_frames is not None and report.frames_captured >= max_frames:
                    break
                if max_duration_s is not None and (time.perf_counter() - t_start) >= max_duration_s:
                    break
                t_loop = time.perf_counter()
                try:
                    sample = await asyncio.to_thread(self.source.read_frame)
                except Exception:
                    sample = None
                if sample is None:
                    report.camera_read_failures += 1
                    consecutive_errs += 1
                    if consecutive_errs >= self.max_consecutive_read_errors:
                        consecutive_errs = 0
                        report.camera_reopens += 1
                        await asyncio.to_thread(self.source.close)
                        await asyncio.sleep(self.reopen_delay_s)
                        try:
                            await asyncio.to_thread(self.source.open)
                        except Exception:
                            continue
                    else:
                        await asyncio.sleep(min(0.05, interval_s * 0.5))
                    continue

                consecutive_errs = 0
                frame_bgr, wire_layout = sample
                frame_id += 1
                report.frames_captured += 1
                now_ms = int(time.time() * 1000)
                tel = self.telemetry_provider(now_ms) if self.telemetry_provider is not None else None
                meta = StereoFrameMeta(
                    robot_id=self.client.robot_id,
                    frame_id=frame_id,
                    device_ts_ms=now_ms,
                    layout=wire_layout,
                    width=int(frame_bgr.shape[1]),
                    height=int(frame_bgr.shape[0]),
                    neck_yaw_deg=tel.neck_yaw_deg if tel is not None else 0.0,
                    neck_pitch_deg=tel.neck_pitch_deg if tel is not None else 0.0,
                    head_moving=tel.head_moving if tel is not None else False,
                )
                sent = await self.client.send_binary_frame(
                    meta, frame_bgr, telemetry=tel, drop_if_disconnected=True
                )
                if sent:
                    report.frames_sent += 1

                rem = interval_s - (time.perf_counter() - t_loop)
                if rem > 0:
                    await asyncio.sleep(rem)
        finally:
            await asyncio.to_thread(self.source.close)

        report.gaze_received = self.client.stats.gaze_received
        report.feedback_received = self.client.stats.feedback_received
        report.wall_s = round(time.perf_counter() - t_start, 3)
        return report


def _parse_cam_index(val: str) -> int | str:
    s = val.strip()
    return int(s) if s.isdigit() else s


async def _run_cli(args: argparse.Namespace) -> UvcStreamReport:
    token = args.token or os.environ.get("VISION_V3_API_TOKEN", "").strip() or None
    source = OpenCvUvcSource(
        camera_index=_parse_cam_index(args.camera_index),
        right_camera_index=_parse_cam_index(args.right_camera_index) if args.right_camera_index else None,
        layout=args.layout,
        width=args.width,
        height=args.height,
        fps=args.fps,
        fourcc=args.fourcc,
        swap_eyes=args.swap_eyes,
    )

    def _on_feedback(msg: dict[str, Any]) -> None:
        fb = msg.get("feedback") or {}
        if args.verbose and fb:
            print(f"[VLM/{msg.get('source', '')}] {fb.get('semantic_answer')} | emotion={fb.get('emotion')}", flush=True)

    async with EdgeVisionWsClient(
        args.url,
        args.robot,
        jpeg_quality=args.jpeg_quality,
        auth_token=token,
        auto_reconnect=True,
        heartbeat_interval_s=args.heartbeat_s,
        on_feedback=_on_feedback,
    ) as client:
        streamer = StereoCameraStreamer(source, client, target_fps=args.fps)
        rep = await streamer.run(
            max_frames=args.max_frames if args.max_frames > 0 else None,
            max_duration_s=args.duration_s if args.duration_s > 0 else None,
        )
        print(json.dumps(rep.__dict__, ensure_ascii=False, indent=2))
        return rep


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Robot Vision V3 USB/UVC Stereo & Mono Camera Streamer")
    p.add_argument("--url", default="ws://127.0.0.1:8780")
    p.add_argument("--robot", default="robot_a")
    p.add_argument("--camera-index", default="0", help="Primary UVC index (0, 1, ...) or video device path")
    p.add_argument("--right-camera-index", default="", help="Right UVC index when --layout dual")
    p.add_argument("--layout", choices=("mono", "sxs", "dual"), default="mono")
    p.add_argument("--width", type=int, default=1280, help="Largest width; mono pictures keep their proportions")
    p.add_argument("--height", type=int, default=720, help="Largest height; mono pictures keep their proportions")
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--fourcc", default="MJPG")
    p.add_argument("--swap-eyes", action="store_true")
    p.add_argument("--jpeg-quality", type=int, default=80)
    p.add_argument("--heartbeat-s", type=float, default=10.0)
    p.add_argument("--max-frames", type=int, default=0, help="0 = stream continuously until Ctrl+C")
    p.add_argument("--duration-s", type=float, default=0.0, help="0 = unlimited")
    p.add_argument("--token", default="", help="Optional Bearer auth token (or env VISION_V3_API_TOKEN)")
    p.add_argument("--verbose", action="store_true")
    ns = p.parse_args(argv)
    asyncio.run(_run_cli(ns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
