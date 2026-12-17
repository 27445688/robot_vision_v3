"""Production GPU Fast-Layer backends (TensorRT 10/11 & ONNX-GPU) for RTX 4090/5090.

Implements all 3 stateless shared GPU branches behind ``SharedGpuInferencePool``:
  1. ``GpuDetPoseBackend``  : RF-DETR Small (COCO-91) + RTMW-L 133-keypoint SimCC whole-body
  2. ``GpuFaceReIDBackend`` : InsightFace SCRFD-10G + ArcFace W600K-R50 + OSNet-AIN x1.0
  3. ``GpuStereoDepthBackend``: NVIDIA Fast-FoundationStereo dynamic-batch metric disparity
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np

from vision_v3.core.types import Box, Keypoints133
from vision_v3.inference.trt_runtime import NativeTrtRunner, OnnxGpuRunner, load_gpu_runner, resolve_model_path

# Standard COCO-91 class ID map used by DETR / RF-DETR models (1-indexed with gaps).
COCO91_LABELS: dict[int, str] = {
    1: "person",
    2: "bicycle",
    3: "car",
    16: "bird",
    17: "cat",
    18: "dog",
    27: "backpack",
    28: "umbrella",
    31: "handbag",
    32: "tie",
    33: "suitcase",
    37: "sports ball",
    44: "bottle",
    46: "wine glass",
    47: "cup",
    48: "fork",
    49: "knife",
    50: "spoon",
    51: "bowl",
    52: "banana",
    53: "apple",
    54: "sandwich",
    55: "orange",
    56: "broccoli",
    57: "carrot",
    60: "donut",
    61: "cake",
    62: "chair",
    63: "couch",
    64: "potted plant",
    67: "dining table",
    72: "tv",
    73: "laptop",
    74: "mouse",
    75: "remote",
    76: "keyboard",
    77: "cell phone",
    84: "book",
    85: "clock",
    86: "vase",
    87: "scissors",
    88: "teddy bear",
    90: "toothbrush",
}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_IMAGENET_MEAN_255 = (123.675, 116.28, 103.53)
_IMAGENET_INV_STD_255 = (1.0 / np.array([58.395, 57.12, 57.375], dtype=np.float32)).reshape(1, 3, 1, 1)
# Precomputed exact per-channel uint8 -> float32 ImageNet normalization LUTs (eliminates float32 scalar div)
_LUT_IMAGENET_R = ((np.arange(256, dtype=np.float32) - 123.675) / 58.395).astype(np.float32)
_LUT_IMAGENET_G = ((np.arange(256, dtype=np.float32) - 116.28) / 57.12).astype(np.float32)
_LUT_IMAGENET_B = ((np.arange(256, dtype=np.float32) - 103.53) / 57.375).astype(np.float32)
_PREP_WORKERS = max(2, min(8, os.cpu_count() or 4))

# Standard InsightFace ArcFace 112x112 5-point canonical alignment template
_ARCFACE_DST_5 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.50) -> list[int]:
    if boxes.shape[0] == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][inter / union <= iou_thr]
    return keep


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return (arr / norm) if norm > 1e-8 else arr


def _preprocess_osnet_crops(crops_bgr: list[np.ndarray], *, width: int = 128, height: int = 256) -> np.ndarray:
    """Convert BGR person crops to exact ImageNet-normalized NCHW float32 RGB for OSNet.

    Uses precomputed per-channel LUTs instead of ``cv2.dnn.blobFromImages`` so RGB mean
    subtraction never depends on OpenCV's internal ``swapRB`` mean-reordering behavior.
    """
    n = len(crops_bgr)
    out = np.empty((n, 3, height, width), dtype=np.float32)
    for idx, crop in enumerate(crops_bgr):
        im = crop
        if im.shape[0] != height or im.shape[1] != width:
            im = cv2.resize(im, (width, height), interpolation=cv2.INTER_LINEAR)
        out[idx, 0] = _LUT_IMAGENET_R[im[:, :, 2]]
        out[idx, 1] = _LUT_IMAGENET_G[im[:, :, 1]]
        out[idx, 2] = _LUT_IMAGENET_B[im[:, :, 0]]
    return out


def _file_sig(path: str | Path) -> str:
    p = resolve_model_path(path)
    if not p.exists():
        return f"missing:{p.name}"
    st = p.stat()
    h = hashlib.sha256(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8")).hexdigest()[:12]
    return f"{p.name}:{st.st_size}:{h}"


# ==================== Branch 1: RF-DETR + RTMW-L 133 ====================


class GpuDetPoseBackend:
    """Real GPU DetPose backend: RF-DETR Small + batched RTMW-L 133-keypoint whole-body."""

    def __init__(
        self,
        detector_model: str,
        pose_model: str,
        *,
        backend: str = "tensorrt",
        detector_kind: str = "rf_detr",
        person_threshold: float = 0.45,
        object_threshold: float = 0.45,
        det_input_size: int = 512,
    ) -> None:
        self.detector_model = detector_model
        self.pose_model = pose_model
        self.backend = backend
        self.detector_kind = detector_kind
        self.person_threshold = person_threshold
        self.object_threshold = object_threshold
        self.det_input_size = det_input_size
        self._det_runner: NativeTrtRunner | OnnxGpuRunner | None = None
        self._pose_runner: NativeTrtRunner | OnnxGpuRunner | None = None
        self._prep_pool: ThreadPoolExecutor | None = None
        self._det_buf: np.ndarray | None = None
        self._pose_buf: np.ndarray | None = None
        self._load_lock = threading.RLock()

    def _get_prep_pool(self) -> ThreadPoolExecutor:
        with self._load_lock:
            if self._prep_pool is None:
                self._prep_pool = ThreadPoolExecutor(max_workers=_PREP_WORKERS, thread_name_prefix="detpose_prep")
            return self._prep_pool

    def load(self) -> "GpuDetPoseBackend":
        with self._load_lock:
            if self._det_runner is None:
                self._det_runner = load_gpu_runner(self.detector_model, backend=self.backend)
            if self._pose_runner is None:
                self._pose_runner = load_gpu_runner(self.pose_model, backend=self.backend)
        return self

    def close(self) -> None:
        with self._load_lock:
            if self._prep_pool is not None:
                self._prep_pool.shutdown(wait=False)
                self._prep_pool = None
            if self._det_runner is not None:
                self._det_runner.close()
                self._det_runner = None
            if self._pose_runner is not None:
                self._pose_runner.close()
                self._pose_runner = None

    def _preprocess_det_batch(self, images_bgr: list[np.ndarray]) -> np.ndarray:
        """Multi-threaded cv2.resize + exact 256-entry float32 LUT directly into reusable NCHW buffer."""
        n = len(images_bgr)
        sz = self.det_input_size
        if self._det_buf is None or self._det_buf.shape[0] < n or self._det_buf.shape[2] != sz:
            self._det_buf = np.empty((max(n, 8), 3, sz, sz), dtype=np.float32)
        out = self._det_buf[:n]

        def _prep_one(idx: int) -> None:
            im = images_bgr[idx]
            if im.shape[0] != sz or im.shape[1] != sz:
                im = cv2.resize(im, (sz, sz), interpolation=cv2.INTER_LINEAR)
            out[idx, 0] = _LUT_IMAGENET_R[im[:, :, 2]]
            out[idx, 1] = _LUT_IMAGENET_G[im[:, :, 1]]
            out[idx, 2] = _LUT_IMAGENET_B[im[:, :, 0]]

        if n <= 1:
            _prep_one(0)
        else:
            list(self._get_prep_pool().map(_prep_one, range(n)))
        return out

    def _preprocess_det(self, image_bgr: np.ndarray) -> np.ndarray:
        return self._preprocess_det_batch([image_bgr])

    def _warp_person_for_rtmw(self, img_bgr: np.ndarray, box: Box) -> tuple[np.ndarray, np.ndarray]:
        bcx, bcy = box.center
        bww = max(8.0, box.width * 1.25)
        bhh = max(8.0, box.height * 1.25)
        aspect = 288.0 / 384.0
        if bww > aspect * bhh:
            bhh = bww / aspect
        else:
            bww = bhh * aspect
        src = np.array(
            [
                [bcx - bww * 0.5, bcy - bhh * 0.5],
                [bcx + bww * 0.5, bcy - bhh * 0.5],
                [bcx - bww * 0.5, bcy + bhh * 0.5],
            ],
            dtype=np.float32,
        )
        dst = np.array([[0.0, 0.0], [288.0, 0.0], [0.0, 384.0]], dtype=np.float32)
        mat = cv2.getAffineTransform(src, dst)
        inv_mat = cv2.getAffineTransform(dst, src)
        crop_bgr = cv2.warpAffine(img_bgr, mat, (288, 384), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return crop_bgr, inv_mat

    def infer_batch(self, images_bgr: list[np.ndarray], bucket_size: int) -> list[Any]:
        from vision_v3.inference.backends import DetPoseRawOutput, RawObjectDet, RawPersonDetPose

        if not images_bgr:
            return []
        with self._load_lock:
            self.load()
            det_runner = self._det_runner
            pose_runner = self._pose_runner
        assert det_runner is not None and pose_runner is not None

        det_in_name = det_runner.input_names[0]
        pose_in_name = pose_runner.input_names[0]

        # 1. Run RF-DETR across all frames in batch (runner auto-chunks if static batch=1)
        det_batch = self._preprocess_det_batch(images_bgr)
        det_out = det_runner.run({det_in_name: det_batch})
        pred_boxes = det_out.get("pred_boxes")
        if pred_boxes is None:
            pred_boxes = det_out.get("dets")
        pred_logits = det_out.get("pred_logits")
        if pred_logits is None:
            pred_logits = det_out.get("logits")
        if pred_logits is None:
            pred_logits = det_out.get("labels")
        if pred_boxes is None or pred_logits is None:
            outs = list(det_out.values())
            pred_boxes, pred_logits = outs[0], outs[1]

        outputs: list[DetPoseRawOutput] = []
        pose_jobs: list[tuple[np.ndarray, Box]] = []
        pose_owners: list[tuple[int, int]] = []  # (frame_idx, person_idx)

        for f_idx, img_bgr in enumerate(images_bgr):
            h, w = img_bgr.shape[:2]
            probs = 1.0 / (1.0 + np.exp(-np.clip(pred_logits[f_idx], -30.0, 30.0)))
            cls_ids = probs.argmax(axis=-1)
            scores = probs.max(axis=-1)
            boxes_norm = pred_boxes[f_idx]

            cx = boxes_norm[:, 0] * w
            cy = boxes_norm[:, 1] * h
            bw = boxes_norm[:, 2] * w
            bh = boxes_norm[:, 3] * h
            xyxy = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=-1)

            people: list[RawPersonDetPose] = []
            objects: list[RawObjectDet] = []

            # People (COCO-91 class 1)
            p_mask = (cls_ids == 1) & (scores >= self.person_threshold)
            p_idxs = np.where(p_mask)[0]
            if p_idxs.size > 0:
                keep = _nms_xyxy(xyxy[p_idxs], scores[p_idxs], iou_thr=0.55)
                for k in keep:
                    raw_i = int(p_idxs[k])
                    x1, y1, x2, y2 = xyxy[raw_i]
                    box = Box(float(x1), float(y1), float(x2), float(y2)).clipped(w, h)
                    if not box.is_valid():
                        continue
                    p_slot = len(people)
                    people.append(RawPersonDetPose(box=box, confidence=float(scores[raw_i]), keypoints=None, track_id=None))
                    pose_jobs.append((img_bgr, box))
                    pose_owners.append((f_idx, p_slot))

            # Desktop objects (non-person COCO classes)
            o_mask = (cls_ids != 1) & (scores >= self.object_threshold)
            o_idxs = np.where(o_mask)[0]
            if o_idxs.size > 0:
                keep_o = _nms_xyxy(xyxy[o_idxs], scores[o_idxs], iou_thr=0.55)
                for k in keep_o:
                    raw_i = int(o_idxs[k])
                    cid = int(cls_ids[raw_i])
                    label = COCO91_LABELS.get(cid)
                    if label is None:
                        continue
                    x1, y1, x2, y2 = xyxy[raw_i]
                    box = Box(float(x1), float(y1), float(x2), float(y2)).clipped(w, h)
                    if box.is_valid():
                        objects.append(RawObjectDet(label=label, box=box, confidence=float(scores[raw_i])))

            outputs.append(DetPoseRawOutput(people=people, objects=objects))

        # 2. Run ONE batched RTMW-L 133 GPU pass with parallel fused warpAffine + LUT preprocessing!
        if pose_jobs:
            n_pose = len(pose_jobs)
            if self._pose_buf is None or self._pose_buf.shape[0] < n_pose:
                self._pose_buf = np.empty((max(n_pose, 16), 3, 384, 288), dtype=np.float32)
            pose_batch = self._pose_buf[:n_pose]
            pose_inv_mats: list[np.ndarray] = [np.empty((2, 3), dtype=np.float32)] * n_pose

            def _prep_pose_one(idx: int) -> None:
                im_bgr, pbox = pose_jobs[idx]
                crop_bgr, inv_m = self._warp_person_for_rtmw(im_bgr, pbox)
                pose_inv_mats[idx] = inv_m
                pose_batch[idx, 0] = _LUT_IMAGENET_R[crop_bgr[:, :, 2]]
                pose_batch[idx, 1] = _LUT_IMAGENET_G[crop_bgr[:, :, 1]]
                pose_batch[idx, 2] = _LUT_IMAGENET_B[crop_bgr[:, :, 0]]

            if n_pose <= 1:
                _prep_pose_one(0)
            else:
                list(self._get_prep_pool().map(_prep_pose_one, range(n_pose)))

            pose_out = pose_runner.run({pose_in_name: pose_batch})
            simcc_x = pose_out.get("simcc_x")
            simcc_y = pose_out.get("simcc_y")
            if simcc_x is None or simcc_y is None:
                pouts = list(pose_out.values())
                simcc_x, simcc_y = pouts[0], pouts[1]

            x_idx = simcc_x.argmax(axis=-1).astype(np.float32) / 2.0
            y_idx = simcc_y.argmax(axis=-1).astype(np.float32) / 2.0
            max_x = simcc_x.max(axis=-1)
            max_y = simcc_y.max(axis=-1)
            # Calibrate MMPose SimCC peak logits (~0..6.5) into [0.0, 1.0] confidence
            confs = np.clip(np.minimum(max_x, max_y) / 6.0, 0.0, 1.0).astype(np.float32)

            for idx, (f_idx, p_slot) in enumerate(pose_owners):
                inv_m = pose_inv_mats[idx]  # (2, 3)
                pts_crop = np.stack([x_idx[idx], y_idx[idx], np.ones(133, dtype=np.float32)], axis=-1)
                pts_xy = pts_crop @ inv_m.T  # (133, 2)
                pts_133 = np.concatenate([pts_xy, confs[idx, :, None]], axis=-1).astype(np.float32)
                outputs[f_idx].people[p_slot].keypoints = Keypoints133(points=pts_133)

        return outputs


# ==================== Branch 3: SCRFD-10G + ArcFace + OSNet ====================


class GpuFaceReIDBackend:
    """Real GPU Face+ReID backend: InsightFace SCRFD-10G + ArcFace W600K-R50 + OSNet-AIN."""

    def __init__(
        self,
        face_detector_model: str,
        face_recog_model: str,
        reid_model: str,
        *,
        backend: str = "tensorrt",
        face_threshold: float = 0.50,
    ) -> None:
        self.face_detector_model = face_detector_model
        self.face_recog_model = face_recog_model
        self.reid_model = reid_model
        self.backend = backend
        self.face_threshold = face_threshold
        self._scrfd: NativeTrtRunner | OnnxGpuRunner | None = None
        self._arcface: NativeTrtRunner | OnnxGpuRunner | None = None
        self._osnet: NativeTrtRunner | OnnxGpuRunner | None = None
        self._anchor_cache: dict[int, np.ndarray] = {}
        self._load_lock = threading.RLock()

    def load(self) -> "GpuFaceReIDBackend":
        with self._load_lock:
            if self._scrfd is None:
                self._scrfd = load_gpu_runner(self.face_detector_model, backend=self.backend)
            if self._arcface is None:
                self._arcface = load_gpu_runner(self.face_recog_model, backend=self.backend)
            if self._osnet is None:
                self._osnet = load_gpu_runner(self.reid_model, backend=self.backend)
        return self

    def close(self) -> None:
        with self._load_lock:
            for attr in ("_scrfd", "_arcface", "_osnet"):
                runner = getattr(self, attr)
                if runner is not None:
                    runner.close()
                    setattr(self, attr, None)

    def weights_signature(self) -> dict[str, Any]:
        return {
            "backend": f"{self.backend}_scrfd_arcface_osnet",
            "recog_sig": _file_sig(self.face_recog_model),
            "reid_sig": _file_sig(self.reid_model),
        }

    def _anchors_for_stride(self, stride: int, size: int = 640) -> np.ndarray:
        cached = self._anchor_cache.get(stride)
        if cached is not None:
            return cached
        fh = size // stride
        fw = size // stride
        yv, xv = np.mgrid[:fh, :fw]
        centers = np.stack([xv, yv], axis=-1).reshape(-1, 2).astype(np.float32) * float(stride)
        # SCRFD-10G uses 2 anchors per spatial location
        anchors = np.repeat(centers, 2, axis=0)
        self._anchor_cache[stride] = anchors
        return anchors

    def _decode_scrfd_outputs(
        self, outs: list[np.ndarray], scale: float, in_size: int = 640
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scores_list: list[np.ndarray] = []
        boxes_list: list[np.ndarray] = []
        kps_list: list[np.ndarray] = []
        strides = (8, 16, 32)
        for idx, stride in enumerate(strides):
            sc = outs[idx].reshape(-1)
            bb = outs[idx + 3].reshape(-1, 4) * float(stride)
            kp = outs[idx + 6].reshape(-1, 10) * float(stride)
            pos = np.where(sc >= self.face_threshold)[0]
            if pos.size == 0:
                continue
            anc = self._anchors_for_stride(stride, in_size)[pos]
            b = bb[pos]
            x1 = anc[:, 0] - b[:, 0]
            y1 = anc[:, 1] - b[:, 1]
            x2 = anc[:, 0] + b[:, 2]
            y2 = anc[:, 1] + b[:, 3]
            boxes_list.append(np.stack([x1, y1, x2, y2], axis=-1) / scale)
            scores_list.append(sc[pos])
            k = kp[pos].reshape(-1, 5, 2)
            k[:, :, 0] += anc[:, 0:1]
            k[:, :, 1] += anc[:, 1:2]
            kps_list.append(k / scale)

        if not boxes_list:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 5, 2), dtype=np.float32),
            )
        boxes = np.concatenate(boxes_list, axis=0)
        scores = np.concatenate(scores_list, axis=0)
        kps = np.concatenate(kps_list, axis=0)
        keep = _nms_xyxy(boxes, scores, iou_thr=0.40)
        return boxes[keep], scores[keep], kps[keep]

    def _detect_faces_scrfd_batch(
        self, images_bgr: list[np.ndarray]
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Batched SCRFD face detection supporting both dynamic [B,N,C] and static [N,C] engines."""
        with self._load_lock:
            scrfd = self._scrfd
        assert scrfd is not None
        if not images_bgr:
            return []
        in_size = 640
        canvases: list[np.ndarray] = []
        scales: list[float] = []
        for img in images_bgr:
            h, w = img.shape[:2]
            scale = min(in_size / float(max(1, w)), in_size / float(max(1, h)))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            canvas = np.zeros((in_size, in_size, 3), dtype=np.uint8)
            canvas[:nh, :nw] = resized
            canvases.append(canvas)
            scales.append(scale)

        blobs = cv2.dnn.blobFromImages(
            canvases,
            scalefactor=1.0 / 128.0,
            size=(in_size, in_size),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
            crop=False,
        )
        in_name = scrfd.input_names[0]
        out_names = scrfd.output_names
        n_imgs = len(images_bgr)

        # Check if runner supports dynamic batch > 1 (or single image)
        can_batch = n_imgs == 1 or getattr(scrfd, "max_batch_size", 1) > 1
        if isinstance(scrfd, OnnxGpuRunner):
            can_batch = n_imgs == 1 or scrfd._static_batch != 1

        if can_batch:
            raw = scrfd.run({in_name: blobs})
            outs_all = [raw[n] for n in out_names]
            results: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for i in range(n_imgs):
                if outs_all[0].ndim == 3:
                    per_outs = [t[i] for t in outs_all]
                elif n_imgs == 1:
                    per_outs = outs_all
                else:
                    per_outs = [t[i * (t.shape[0] // n_imgs) : (i + 1) * (t.shape[0] // n_imgs)] for t in outs_all]
                results.append(self._decode_scrfd_outputs(per_outs, scales[i], in_size))
            return results

        # Static batch=1 fallback
        results = []
        for i in range(n_imgs):
            raw = scrfd.run({in_name: blobs[i : i + 1]})
            per_outs = [raw[n] for n in out_names]
            results.append(self._decode_scrfd_outputs(per_outs, scales[i], in_size))
        return results

    def _detect_faces_scrfd(self, image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (boxes_xyxy [N,4], scores [N], landmarks5 [N,5,2]) in pixel coords."""
        return self._detect_faces_scrfd_batch([image_bgr])[0]

    def _align_face_bgr_112(self, image_bgr: np.ndarray, lmk5: np.ndarray | None) -> np.ndarray:
        if lmk5 is not None and lmk5.shape == (5, 2):
            m, _ = cv2.estimateAffinePartial2D(lmk5.astype(np.float32), _ARCFACE_DST_5, method=cv2.LMEDS)
            if m is not None:
                return cv2.warpAffine(image_bgr, m, (112, 112), borderValue=0.0)
        return cv2.resize(image_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)

    def _align_face_112(self, image_bgr: np.ndarray, lmk5: np.ndarray | None) -> np.ndarray:
        aligned = self._align_face_bgr_112(image_bgr, lmk5)
        return cv2.dnn.blobFromImage(
            aligned, scalefactor=1.0 / 127.5, size=(112, 112), mean=(127.5, 127.5, 127.5), swapRB=True, crop=False
        )[0]

    def _crop_osnet_bgr(self, image_bgr: np.ndarray, box: Box) -> np.ndarray | None:
        h, w = image_bgr.shape[:2]
        ib = box.clipped(w, h).to_int()
        crop = image_bgr[ib["y1"] : max(ib["y1"] + 1, ib["y2"]), ib["x1"] : max(ib["x1"] + 1, ib["x2"])]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)

    def embed_crop(self, face_bgr: np.ndarray) -> np.ndarray | None:
        if face_bgr is None or face_bgr.size == 0:
            return None
        with self._load_lock:
            self.load()
            arcface = self._arcface
        assert arcface is not None
        lmk5: np.ndarray | None = None
        if min(face_bgr.shape[:2]) >= 40:
            boxes, scores, kps = self._detect_faces_scrfd(face_bgr)
            if boxes.shape[0] > 0:
                best = int(np.argmax(scores))
                lmk5 = kps[best]
        aligned = self._align_face_bgr_112(face_bgr, lmk5)
        blob = cv2.dnn.blobFromImage(
            aligned, scalefactor=1.0 / 127.5, size=(112, 112), mean=(127.5, 127.5, 127.5), swapRB=True, crop=False
        )
        in_name = arcface.input_names[0]
        out = arcface.run({in_name: blob})
        emb = next(iter(out.values()))[0]
        return _l2_normalize(emb)

    def infer_batch(self, items: list[Any], bucket_size: int) -> list[Any]:
        from vision_v3.inference.backends import FaceReIDRawOutput, RawFaceResult

        if not items:
            return []
        with self._load_lock:
            self.load()
            arcface = self._arcface
            osnet = self._osnet
        assert arcface is not None and osnet is not None

        face_crops_bgr: list[np.ndarray] = []
        face_meta: list[tuple[int, Box, float, np.ndarray]] = []  # (item_idx, box, score, lmk5)

        reid_crops_bgr: list[np.ndarray] = []
        reid_meta: list[tuple[int, int]] = []  # (item_idx, person_idx)

        results = [
            FaceReIDRawOutput(faces=[], body_reid_embeddings=[None] * len(item.person_boxes))
            for item in items
        ]

        batch_faces = self._detect_faces_scrfd_batch([item.image_bgr for item in items])
        for idx, item in enumerate(items):
            img = item.image_bgr
            h, w = img.shape[:2]
            boxes, scores, kps = batch_faces[idx]
            for f_i in range(boxes.shape[0]):
                x1, y1, x2, y2 = boxes[f_i]
                fbox = Box(float(x1), float(y1), float(x2), float(y2)).clipped(w, h)
                if not fbox.is_valid():
                    continue
                lmk = kps[f_i]
                face_crops_bgr.append(self._align_face_bgr_112(img, lmk))
                face_meta.append((idx, fbox, float(scores[f_i]), lmk))

            for p_i, pbox in enumerate(item.person_boxes):
                crop = self._crop_osnet_bgr(img, pbox)
                if crop is not None:
                    reid_crops_bgr.append(crop)
                    reid_meta.append((idx, p_i))

        # Batched ArcFace GPU pass
        if face_crops_bgr:
            arc_in = cv2.dnn.blobFromImages(
                face_crops_bgr, scalefactor=1.0 / 127.5, size=(112, 112), mean=(127.5, 127.5, 127.5), swapRB=True, crop=False
            )
            arc_out = arcface.run({arcface.input_names[0]: arc_in})
            arc_embs = next(iter(arc_out.values()))
            for i, (item_idx, fbox, score, lmk) in enumerate(face_meta):
                results[item_idx].faces.append(
                    RawFaceResult(
                        box=fbox,
                        confidence=score,
                        embedding=_l2_normalize(arc_embs[i]),
                        landmarks5=lmk.astype(np.float32),
                    )
                )

        # Batched OSNet-AIN Body ReID GPU pass (exact ImageNet RGB LUT normalization)
        if reid_crops_bgr:
            os_in = _preprocess_osnet_crops(reid_crops_bgr, width=128, height=256)
            os_out = osnet.run({osnet.input_names[0]: os_in})
            os_embs = next(iter(os_out.values()))
            for i, (item_idx, p_i) in enumerate(reid_meta):
                results[item_idx].body_reid_embeddings[p_i] = _l2_normalize(os_embs[i])

        return results


# ==================== Branch 2: Fast-FoundationStereo ====================


class GpuStereoDepthBackend:
    """Real GPU Stereo Depth backend running NVIDIA Fast-FoundationStereo (divisible-by-32)."""

    def __init__(
        self,
        model_path: str,
        *,
        backend: str = "tensorrt",
        input_width: int = 480,
        input_height: int = 256,
    ) -> None:
        self.model_path = model_path
        self.backend = backend
        # Fast-FoundationStereo requires H and W divisible by 32
        self.input_width = max(64, (int(input_width) // 32) * 32)
        self.input_height = max(64, (int(input_height) // 32) * 32)
        self._runner: NativeTrtRunner | OnnxGpuRunner | None = None
        self._load_lock = threading.RLock()

    def load(self) -> "GpuStereoDepthBackend":
        with self._load_lock:
            if self._runner is None:
                self._runner = load_gpu_runner(self.model_path, backend=self.backend)
        return self

    def close(self) -> None:
        with self._load_lock:
            if self._runner is not None:
                self._runner.close()
                self._runner = None

    def _prep_eye(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(
            cv2.resize(bgr, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        )
        # NVIDIA Fast-FoundationStereo ONNX expects float32 [0..255] NCHW RGB
        return rgb.astype(np.float32).transpose(2, 0, 1)

    def infer_batch(self, items: list[Any], bucket_size: int) -> list[Any]:
        from vision_v3.inference.backends import StereoDepthRawOutput

        if not items:
            return []
        with self._load_lock:
            self.load()
            runner = self._runner
        assert runner is not None

        left_batch = cv2.dnn.blobFromImages(
            [it.left_bgr for it in items], scalefactor=1.0, size=(self.input_width, self.input_height), swapRB=True, crop=False
        )
        right_batch = cv2.dnn.blobFromImages(
            [it.right_bgr for it in items], scalefactor=1.0, size=(self.input_width, self.input_height), swapRB=True, crop=False
        )

        in_names = runner.input_names
        left_key = "left_image" if "left_image" in in_names else in_names[0]
        right_key = "right_image" if "right_image" in in_names else in_names[1]
        raw = runner.run({left_key: left_batch, right_key: right_batch})
        disps = next(iter(raw.values()))  # (B, 1, H, W)

        outputs: list[StereoDepthRawOutput] = []
        for idx, item in enumerate(items):
            orig_w = max(1, int(item.left_bgr.shape[1]))
            fx_scaled = float(item.fx) * (self.input_width / float(orig_w))
            disp = disps[idx, 0].astype(np.float32)
            depth = np.zeros_like(disp, dtype=np.float32)
            valid = np.isfinite(disp) & (disp > 0.5)
            depth[valid] = (fx_scaled * float(item.baseline_m)) / disp[valid]
            outputs.append(StereoDepthRawOutput(depth_map_m=depth))
        return outputs
