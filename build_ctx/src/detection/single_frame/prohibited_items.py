# src/detection/single_frame/prohibited_items.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from ultralytics import YOLO


@dataclass
class ProhibitedItemsConfig:
    yolo_ckpt: str = "models/yolov8n.pt"

    # Start low to reduce false negatives
    conf: float = 0.30
    iou: float = 0.50
    imgsz: int = 1280

    phone_class_id: int = 67  # COCO: cell phone

    # Filter tiny junk boxes (reduces false positives when conf is low)
    min_box_area_frac: float = 0.002  # 0.2% of image area (tune 0.001~0.005)

    # Optional: keep only top-K phone boxes (usually 1 is enough)
    topk: int = 3


class ProhibitedItemsDetector:
    name = "prohibited_items"

    def __init__(self, cfg: ProhibitedItemsConfig | None = None):
        self.cfg = cfg or ProhibitedItemsConfig()
        self.model = YOLO(self.cfg.yolo_ckpt)

    def _filter_boxes(
        self,
        xyxy: np.ndarray,
        confs: np.ndarray,
        img_h: int,
        img_w: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if xyxy.size == 0:
            return xyxy, confs

        # area filter
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        min_area = self.cfg.min_box_area_frac * float(img_h * img_w)

        keep = areas >= min_area
        xyxy = xyxy[keep]
        confs = confs[keep]

        if xyxy.size == 0:
            return xyxy, confs

        # keep top-k by confidence
        order = np.argsort(-confs)
        order = order[: self.cfg.topk]
        return xyxy[order], confs[order]

    def detect(self, frame_bgr: np.ndarray, return_vis: bool = False) -> Dict[str, Any]:
        if frame_bgr is None or frame_bgr.size == 0:
            return {"detector": self.name, "violation": False, "reason": "empty_frame", "meta": {}}

        h, w = frame_bgr.shape[:2]

        res = self.model(
            frame_bgr,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            imgsz=self.cfg.imgsz,
            classes=[self.cfg.phone_class_id],
            verbose=False,
        )[0]

        if res.boxes is None or len(res.boxes) == 0:
            return {
                "detector": self.name,
                "violation": False,
                "reason": "ok",
                "meta": {
                    "num_phones": 0,
                    "conf": float(self.cfg.conf),
                    "imgsz": int(self.cfg.imgsz),
                    "iou": float(self.cfg.iou),
                    "min_box_area_frac": float(self.cfg.min_box_area_frac),
                },
            }

        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy().astype(float)

        xyxy_f, confs_f = self._filter_boxes(xyxy, confs, h, w)
        phone_detected = xyxy_f.size > 0

        meta: Dict[str, Any] = {
            "num_phones": int(len(xyxy_f)),
            "raw_num_phones": int(len(xyxy)),
            "conf": float(self.cfg.conf),
            "imgsz": int(self.cfg.imgsz),
            "iou": float(self.cfg.iou),
            "phone_class_id": int(self.cfg.phone_class_id),
            "min_box_area_frac": float(self.cfg.min_box_area_frac),
            "kept_confs": [float(x) for x in confs_f.tolist()] if phone_detected else [],
        }

        if phone_detected and return_vis:
            # Easiest: reuse Ultralytics plot (plots raw boxes). If you want it to plot only filtered boxes,
            # tell me and I’ll provide a custom drawing function.
            meta["vis_bgr"] = res.plot()

        return {
            "detector": self.name,
            "violation": bool(phone_detected),
            "reason": "phone_detected" if phone_detected else "ok",
            "meta": meta,
        }
