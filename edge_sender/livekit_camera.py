"""Publish a camera to its robot's LiveKit room; a video file can stand in for the camera.

The token says which robot this is: it opens that robot's room and no other. Every robot has its
own, made with ``python -m vision_v3 camera-token``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from typing import Any

import cv2

from edge_sender.uvc_camera import fit

RETRY_S = 5.0


class ReplacedError(RuntimeError):
    """Another board has joined as the same robot, and LiveKit has thrown this one out."""


def _open(camera: int | str, width: int, height: int, fps: float) -> tuple[Any, float]:
    """The opened camera or file, and how many frames per second to take from it."""
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {camera!r}")
    if isinstance(camera, str) and os.path.isfile(camera):
        return capture, fps or capture.get(cv2.CAP_PROP_FPS) or 25.0
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    for setting, value in (
        (cv2.CAP_PROP_FRAME_WIDTH, width),
        (cv2.CAP_PROP_FRAME_HEIGHT, height),
        (cv2.CAP_PROP_FPS, fps or 15.0),
        (cv2.CAP_PROP_BUFFERSIZE, 1),
    ):
        capture.set(setting, value)
    return capture, fps or 15.0


async def publish(
    url: str, token: str, camera: int | str, *, width: int = 1280, height: int = 720, fps: float = 0.0
) -> None:
    """Publish until the connection is lost for good; LiveKit gets over short interruptions itself."""
    from livekit import rtc

    room = rtc.Room()
    lost: asyncio.Future[int] = asyncio.get_running_loop().create_future()
    room.on("disconnected", lambda reason: None if lost.done() else lost.set_result(reason))
    await room.connect(url, token, rtc.RoomOptions(auto_subscribe=False))
    capture = picture = None
    try:
        due = time.monotonic()
        while not lost.done():
            if capture is None:
                capture, rate = await asyncio.to_thread(_open, camera, width, height, fps)
            ok, bgr = await asyncio.to_thread(capture.read)
            if not ok:  # the file has ended, or the camera was unplugged
                capture.release()
                capture = None
                await asyncio.sleep(0.1)
                continue
            rgb = cv2.cvtColor(fit(bgr, width, height), cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if picture is None:
                picture = rtc.VideoSource(w, h)
                await room.local_participant.publish_track(
                    rtc.LocalVideoTrack.create_video_track("camera", picture),
                    # Everybody who watches wants the full picture, so smaller copies would only cost upload
                    rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA, simulcast=False),
                )
                who = room.local_participant.identity
                print(f"publishing {camera!r} ({w}x{h}) to room {room.name!r} as {who!r}", flush=True)
            picture.capture_frame(rtc.VideoFrame(w, h, rtc.VideoBufferType.RGB24, rgb.tobytes()))
            due = max(due + 1.0 / rate, time.monotonic() - 1.0 / rate)
            await asyncio.sleep(max(0.0, due - time.monotonic()))
        reason = rtc.DisconnectReason.Name(lost.result())
        if reason == "DUPLICATE_IDENTITY":
            raise ReplacedError("another board is publishing with this robot's token")
        raise ConnectionError(f"disconnected: {reason}")
    finally:
        if capture is not None:
            capture.release()
        await room.disconnect()


async def _publish_forever(args: argparse.Namespace) -> None:
    camera = int(args.camera_index) if args.camera_index.isdigit() else args.camera_index
    while True:
        try:
            await publish(args.url, args.token, camera, width=args.width, height=args.height, fps=args.fps)
        except ReplacedError:
            raise  # coming back would throw the other one out in turn, and so on
        except Exception as exc:
            print(f"{exc}; trying again in {RETRY_S:.0f} s", file=sys.stderr, flush=True)
            await asyncio.sleep(RETRY_S)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Publish a camera or a video file to a robot's LiveKit room")
    p.add_argument("--url", default=os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880"))
    p.add_argument("--token", default=os.environ.get("LIVEKIT_TOKEN", ""), help="or set LIVEKIT_TOKEN")
    p.add_argument("--camera-index", default="0", help="camera number, device path or video file (played in a loop)")
    p.add_argument("--width", type=int, default=1280, help="larger pictures are shrunk, keeping their proportions")
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=0.0, help="default: 15 for a camera, the file's own rate for a file")
    args = p.parse_args(argv)
    if not args.token:
        p.error("a token is needed: python -m vision_v3 camera-token <robot>")
    try:
        asyncio.run(_publish_forever(args))
    except ReplacedError as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
