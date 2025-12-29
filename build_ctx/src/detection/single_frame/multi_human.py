from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

from src.detection.multi_face import MultiFaceDetector


@dataclass
class MultiHumanConfig:
    alert_threshold: int = 1  # static images

    yolo_ckpt: str = "models/yolov8n.pt"
    yolo_conf: float = 0.55
    yolo_iou: float = 0.50
    yolo_imgsz: int = 1280

    face_prob_th: float = 0.90
    min_humans_for_multi: int = 2

    dedup_iou_th: float = 0.60          # merge YOLO person boxes that overlap a lot
    separate_iou_th: float = 0.20       # extra person must overlap main person less than this
    min_person_area_frac: float = 0.02  # ignore tiny person boxes (2% of image area)


class DummyLogger:
    def log_alert(self, code, msg):
        print(f"[ALERT] {code}: {msg}")


class MultiHumanDetector:
    """
    violation=True means "multiple humans/faces detected".
    Bounding boxes are produced ONLY when violation=True and return_vis=True.
    """
    name = "multi_human"
    print("using multi_human")
    def __init__(self, cfg: MultiHumanConfig, logger: Optional[Any] = None):
        self.cfg = cfg
        self.yolo = YOLO(cfg.yolo_ckpt)

        mf_cfg = {"detection": {"multi_face": {"alert_threshold": cfg.alert_threshold}}}
        self.multi_face = MultiFaceDetector(mf_cfg)
        self.multi_face.set_alert_logger(logger if logger is not None else DummyLogger())

    def _yolo_person_boxes(self, frame_bgr: np.ndarray) -> Tuple[List[List[float]], List[float]]:
        res = self.yolo(
            frame_bgr,
            classes=[0],  # COCO person only
            conf=self.cfg.yolo_conf,
            iou=self.cfg.yolo_iou,
            imgsz=self.cfg.yolo_imgsz,
            verbose=False,
        )[0]

        if res.boxes is None or len(res.boxes) == 0:
            return [], []

        boxes = res.boxes.xyxy.cpu().numpy().tolist()
        confs = res.boxes.conf.cpu().numpy().astype(float).tolist()
        return boxes, confs

    @staticmethod
    def _area_xyxy(b: List[float]) -> float:
        x1, y1, x2, y2 = b
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @staticmethod
    def _box_iou(a: List[float], b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 1e-6 else 0.0

    def _dedup_person_boxes(
        self, boxes: List[List[float]], confs: List[float]
    ) -> Tuple[List[List[float]], List[float]]:
        if not boxes:
            return [], []

        order = sorted(range(len(boxes)), key=lambda i: confs[i], reverse=True)
        keep_boxes: List[List[float]] = []
        keep_confs: List[float] = []

        for i in order:
            b = boxes[i]
            c = confs[i]
            is_dup = any(self._box_iou(b, kb) > self.cfg.dedup_iou_th for kb in keep_boxes)
            if not is_dup:
                keep_boxes.append(b)
                keep_confs.append(c)

        return keep_boxes, keep_confs

    def _mtcnn_face_boxes(self, frame_bgr: np.ndarray) -> Tuple[List[List[float]], List[float]]:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        boxes, probs = self.multi_face.detector.detect(frame_rgb)

        if boxes is None or probs is None:
            return [], []

        out_boxes, out_probs = [], []
        for b, p in zip(boxes, probs):
            if p is None:
                continue
            p = float(p)
            if p >= self.cfg.face_prob_th:
                out_boxes.append([float(x) for x in b])
                out_probs.append(p)
        return out_boxes, out_probs

    @staticmethod
    def _draw_boxes(
        frame_bgr: np.ndarray,
        person_boxes: List[List[float]],
        person_confs: List[float],
        face_boxes: List[List[float]],
        face_probs: List[float],
    ) -> np.ndarray:
        vis = frame_bgr.copy()

        # persons in GREEN
        for (box, c) in zip(person_boxes, person_confs):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"person {c:.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

        # faces in BLUE
        for (box, p) in zip(face_boxes, face_probs):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                vis,
                f"face {p:.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                1,
            )

        return vis

    def detect(self, frame_bgr: np.ndarray, return_vis: bool = False) -> Dict[str, Any]:
        if frame_bgr is None or frame_bgr.size == 0:
            return {"detector": self.name, "violation": False, "reason": "empty_frame", "meta": {}}

        H, W = frame_bgr.shape[:2]
        min_area = self.cfg.min_person_area_frac * float(H * W)

        person_boxes, person_confs = self._yolo_person_boxes(frame_bgr)
        face_boxes, face_probs = self._mtcnn_face_boxes(frame_bgr)

        person_boxes, person_confs = self._dedup_person_boxes(person_boxes, person_confs)

        filtered = [(b, c) for (b, c) in zip(person_boxes, person_confs) if self._area_xyxy(b) >= min_area]
        person_boxes = [b for b, _ in filtered]
        person_confs = [c for _, c in filtered]

        person_count = len(person_boxes)
        face_count = len(face_boxes)

        if face_count >= 2:
            combined_count = face_count
            is_multi = True
        else:
            main_face = None
            if face_count == 1:
                main_face = face_boxes[0]
            elif face_count > 1:
                main_face = max(face_boxes, key=self._area_xyxy)

            if main_face is not None and person_count > 0:
                ious = [self._box_iou(pb, main_face) for pb in person_boxes]
                main_idx = int(np.argmax(ious)) if ious else 0
                main_person = person_boxes[main_idx]

                extra = 0
                for j, pb in enumerate(person_boxes):
                    if j == main_idx:
                        continue
                    if self._box_iou(pb, main_person) < self.cfg.separate_iou_th:
                        extra += 1

                combined_count = 1 + extra  # main + extras
            else:
                combined_count = person_count

            is_multi = combined_count >= self.cfg.min_humans_for_multi

        meta = {
            "yolo_persons": int(person_count),
            "mtcnn_faces": int(face_count),
            "combined_count": int(combined_count),
            "min_humans_for_multi": int(self.cfg.min_humans_for_multi),
            "dedup_iou_th": float(self.cfg.dedup_iou_th),
            "separate_iou_th": float(self.cfg.separate_iou_th),
            "min_person_area_frac": float(self.cfg.min_person_area_frac),
        }

        if is_multi and return_vis:
            meta["vis_bgr"] = self._draw_boxes(frame_bgr, person_boxes, person_confs, face_boxes, face_probs)

        reason = "ok"
        if is_multi:
            reason = f"multi detected: combined={combined_count} (persons={person_count}, faces={face_count})"

        return {"detector": self.name, "violation": bool(is_multi), "reason": reason, "meta": meta}


def run_multi_human_folder(
    detector: MultiHumanDetector,
    folder: str = "proctoring_images/multi_human",
    cols: int = 4,
) -> None:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    files = sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(exts) and os.path.isfile(os.path.join(folder, f))
    )

    if not files:
        print(f"No images found in: {folder}")
        return

    true_cases: List[Tuple[str, np.ndarray]] = []

    for fname in files:
        path = os.path.join(folder, fname)
        frame = cv2.imread(path)
        if frame is None:
            continue

        out = detector.detect(frame, return_vis=True)
        is_multi = bool(out.get("violation", False))
        print(f"{fname}\t{is_multi}\tmeta={out.get('meta', {})}")

        if is_multi and "vis_bgr" in out.get("meta", {}):
            vis_rgb = cv2.cvtColor(out["meta"]["vis_bgr"], cv2.COLOR_BGR2RGB)
            true_cases.append((fname, vis_rgb))

    if not true_cases:
        print("\nNo multiple-human detections to display")
        return

    n = len(true_cases)
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))

    for i, (fname, img_rgb) in enumerate(true_cases, start=1):
        ax = plt.subplot(rows, cols, i)
        ax.imshow(img_rgb)
        ax.axis("off")
        ax.set_title(fname, fontsize=9)

    for j in range(n + 1, rows * cols + 1):
        ax = plt.subplot(rows, cols, j)
        ax.axis("off")

    plt.tight_layout()
    plt.show()
