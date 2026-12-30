"""Whether the camera itself is turning, because the robot moves its head.

A board that only sends pictures does not say so, and then everybody seems to be on the move, those who
sit still too. The background tells: it moves as a whole.
"""

from __future__ import annotations

import numpy as np

from vision_v3.core.types import Box

TURNING_PX_PER_S = 25.0  # slower than this, nobody who sits still is taken for somebody on the move
_COLUMNS = 80  # the pictures are compared as coarse copies, this many cells wide
_BLOCK = 15  # and in blocks of this many cells each way, so that a television in the background is outvoted
_MIN_BLOCKS = 3


class CameraMotion:
    """Compares each picture with the one before. One per robot."""

    def __init__(self) -> None:
        self._last: tuple[np.ndarray, np.ndarray, int] | None = None
        self._vx = 0.0

    def is_turning(self, bgr: np.ndarray, people: list[Box], now_ms: int) -> bool:
        """Whether the background moves sideways. People are left out, as they move by themselves."""
        cell = max(1, bgr.shape[1] // _COLUMNS)
        coarse, background = _coarse(bgr, cell), _outside(people, bgr.shape, cell)
        last, self._last = self._last, (coarse, background, now_ms)
        if last is None or last[0].shape != coarse.shape or not 10 <= now_ms - last[2] <= 600:
            self._vx = 0.0
            return False
        shift, too_far = _sideways_shift(last[0], coarse, last[1] & background)
        speed = shift * cell * 1000.0 / (now_ms - last[2])
        speed = max(-4 * TURNING_PX_PER_S, min(4 * TURNING_PX_PER_S, speed))  # so it is soon over once the head stops
        self._vx = 0.6 * self._vx + 0.4 * speed  # smoothed like people's own speed
        return too_far or abs(self._vx) >= TURNING_PX_PER_S


def _coarse(bgr: np.ndarray, cell: int) -> np.ndarray:
    """One brightness per cell, from 16 of its pixels."""
    rows, columns = bgr.shape[0] // cell, bgr.shape[1] // cell
    inside = np.arange(4) * cell // 4
    y, x = ((np.arange(count)[:, None] * cell + inside).ravel() for count in (rows, columns))
    few = bgr[y][:, x, 1].reshape(rows, 4, 4 * columns).mean(axis=1, dtype=np.float32)
    return few.reshape(rows, columns, 4).mean(axis=2)


def _outside(people: list[Box], shape: tuple[int, ...], cell: int) -> np.ndarray:
    background = np.ones((shape[0] // cell, shape[1] // cell), dtype=bool)
    for box in people:
        x1, y1, x2, y2 = (int(v // cell) for v in (box.x1, box.y1, box.x2, box.y2))
        background[max(0, y1 - 1) : max(0, y2 + 2), max(0, x1 - 1) : max(0, x2 + 2)] = False
    return background


def _sideways_shift(before: np.ndarray, after: np.ndarray, background: np.ndarray) -> tuple[float, bool]:
    """How many cells the background moved to the right, and whether it moved too far to tell."""
    rows, columns = before.shape[0] // _BLOCK, before.shape[1] // _BLOCK
    if rows * columns < _MIN_BLOCKS:
        return 0.0, False

    def per_block(cells: np.ndarray) -> np.ndarray:
        cells = cells[: rows * _BLOCK, : columns * _BLOCK]
        return cells.reshape(rows, _BLOCK, columns, _BLOCK).sum(axis=(1, 3)).ravel()

    seen = background.astype(np.float32)
    count = np.maximum(per_block(seen), 1.0)
    slope_y, slope_x = np.gradient((before + after) / 2.0)
    parts = {"x": slope_x, "y": slope_y, "t": after - before}
    mean = {name: per_block(part * seen) / count for name, part in parts.items()}

    def together(a: str, b: str) -> np.ndarray:  # without the means: brighter or darker as a whole is no movement
        return per_block(parts[a] * parts[b] * seen) / count - mean[a] * mean[b]

    xx, yy, xy = together("x", "x"), together("y", "y"), together("x", "y")
    certain = xx * yy - xy * xy
    usable = (count >= _BLOCK * _BLOCK / 3) & (xx >= 1.0)  # not hidden by people, and not a bare wall
    usable &= certain >= 0.05 * xx * (xx + yy)  # nor edges that only run one way
    if usable.sum() < _MIN_BLOCKS:
        return 0.0, False
    xt, yt = together("x", "t"), together("y", "t")
    certain = np.where(usable, certain, 1.0)
    across, down = (xy * yt - yy * xt) / certain, (xy * xt - xx * yt) / certain
    unexplained = together("t", "t") + across * xt + down * yt
    too_far = np.median(unexplained[usable] / (xx + yy)[usable]) > 1.0
    return float(np.median(across[usable])), bool(too_far)
