"""Lightweight YOLOX-Nano ONNX CPU detector (3.66 MB, zero PyTorch dependency)."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from trackguard.tracker.geometry import Detection

logger = logging.getLogger(__name__)

YOLOX_NANO_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "yolox_nano.onnx"

# Trackable dynamic COCO classes (person, bicycle, car, motorcycle, bus, train, truck, boat)
TRACKABLE_COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
}


def per_class_nms(
    boxes_tlwh: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    conf_threshold: float,
    nms_threshold: float,
) -> list[int]:
    """Run OpenCV NMS independently per class ID and return indices sorted by score."""
    if len(boxes_tlwh) == 0:
        return []
    boxes_arr = np.asarray(boxes_tlwh, dtype=np.float64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    cls_arr = np.asarray(class_ids, dtype=np.int64)

    kept: list[int] = []
    for cid in np.unique(cls_arr).tolist():
        orig_indices = np.flatnonzero(cls_arr == cid)
        indices = cv2.dnn.NMSBoxes(
            boxes_arr[orig_indices].tolist(),
            scores_arr[orig_indices].tolist(),
            conf_threshold,
            nms_threshold,
        )
        if len(indices) == 0:
            continue
        flat = np.array(indices).reshape(-1).tolist()
        for local_i in flat:
            kept.append(int(orig_indices[local_i]))

    kept.sort(key=lambda idx: (-float(scores_arr[idx]), idx))
    return kept


class YOLOXOnnxDetector:
    """CPU-friendly YOLOX-Nano detector backed by ONNX Runtime or OpenCV DNN."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        input_size: tuple[int, int] = (416, 416),
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.45,
        target_classes: dict[int, str] | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.target_classes = target_classes or TRACKABLE_COCO_CLASSES

        self._ensure_model()
        self._ort_session = None
        self._ort_input_name = None
        self._cv_net = None
        self._backend = "unknown"
        self._load_backend()
        self._grids, self._strides = self._build_grids(self.input_size)

    def _ensure_model(self) -> None:
        if self.model_path.exists() and self.model_path.stat().st_size > 100_000:
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Downloading YOLOX-Nano ONNX weights to %s ...", self.model_path)
        req = urllib.request.Request(YOLOX_NANO_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, self.model_path.open("wb") as f:
            while chunk := resp.read(1024 * 256):
                f.write(chunk)
        logger.info("Downloaded YOLOX-Nano ONNX (%d bytes)", self.model_path.stat().st_size)

    def _load_backend(self) -> None:
        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self._ort_session = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self._backend = "onnxruntime"
        except Exception:
            self._cv_net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self._backend = "opencv_dnn"
        logger.info("Loaded YOLOX-Nano detector using backend=%s", self._backend)

    @property
    def backend_name(self) -> str:
        return self._backend

    @staticmethod
    def _build_grids(input_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        ih, iw = input_size
        grids, strides = [], []
        for s in (8, 16, 32):
            gh, gw = ih // s, iw // s
            yv, xv = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
            grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
            grids.append(grid)
            strides.append(np.full((grid.shape[0], 1), s, dtype=np.float32))
        return np.concatenate(grids, axis=0).astype(np.float32), np.concatenate(strides, axis=0)

    def _preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        ih, iw = self.input_size
        fh, fw = frame_bgr.shape[:2]
        scale = min(ih / max(fh, 1), iw / max(fw, 1))
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))

        padded = np.full((ih, iw, 3), 114, dtype=np.uint8)
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded[:nh, :nw] = resized

        # YOLOX expects NCHW float32 BGR in [0, 255]
        blob = np.transpose(padded, (2, 0, 1))[None, ...].astype(np.float32)
        return blob, scale

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run object detection on a single BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        fh, fw = frame_bgr.shape[:2]
        blob, scale = self._preprocess(frame_bgr)

        if self._ort_session is not None:
            raw = self._ort_session.run(None, {self._ort_input_name: blob})[0][0]
        else:
            assert self._cv_net is not None
            self._cv_net.setInput(blob)
            raw = self._cv_net.forward()[0]

        # Decode raw (N, 85): [tx, ty, tw, th, obj_conf, cls_0..cls_79]
        cxcy = (raw[:, :2] + self._grids) * self._strides
        wh = np.exp(np.clip(raw[:, 2:4], -10.0, 10.0)) * self._strides
        obj_conf = raw[:, 4:5]
        cls_scores = raw[:, 5:]

        cls_ids = np.argmax(cls_scores, axis=1)
        cls_conf = cls_scores[np.arange(len(raw)), cls_ids]
        scores = (obj_conf[:, 0] * cls_conf)

        allowed_mask = np.isin(cls_ids, list(self.target_classes.keys()))
        keep = (scores >= self.conf_threshold) & allowed_mask
        if not np.any(keep):
            return []

        cxcy = cxcy[keep] / scale
        wh = wh[keep] / scale
        scores_k = scores[keep]
        cls_k = cls_ids[keep]

        x1 = np.clip(cxcy[:, 0] - 0.5 * wh[:, 0], 0.0, float(fw))
        y1 = np.clip(cxcy[:, 1] - 0.5 * wh[:, 1], 0.0, float(fh))
        w = np.clip(wh[:, 0], 1.0, float(fw) - x1)
        h = np.clip(wh[:, 1], 1.0, float(fh) - y1)

        boxes_tlwh = np.stack([x1, y1, w, h], axis=1)
        flat_indices = per_class_nms(
            boxes_tlwh,
            scores_k,
            cls_k,
            self.conf_threshold,
            self.nms_threshold,
        )
        if not flat_indices:
            return []

        detections: list[Detection] = []
        for idx in flat_indices:
            detections.append(
                Detection(
                    bbox_tlwh=boxes_tlwh[idx].astype(np.float64),
                    confidence=float(scores_k[idx]),
                    class_id=int(cls_k[idx]),
                )
            )
        return detections
