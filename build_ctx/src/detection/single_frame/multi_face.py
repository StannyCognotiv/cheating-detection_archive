import cv2
import torch
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, Optional
from facenet_pytorch import MTCNN

@dataclass
class MultiFaceSingleFrameConfig:
    min_face_size: int = 40
    thresholds: tuple = (0.6, 0.7, 0.7)
    face_prob_th: float = 0.90          # count only faces above this confidence
    min_faces_for_multi: int = 2        # "multiple faces" threshold

class MultiFaceSingleFrameDetector:
    """
    Single-frame multi-face detector.
    violation=True means: >= min_faces_for_multi faces with prob >= face_prob_th.
    """
    name = "multi_face"

    def __init__(self, cfg: MultiFaceSingleFrameConfig | None = None, alert_logger: Optional[Any] = None):
        self.cfg = cfg or MultiFaceSingleFrameConfig()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.detector = MTCNN(
            keep_all=True,
            post_process=False,
            min_face_size=self.cfg.min_face_size,
            thresholds=list(self.cfg.thresholds),
            device=self.device,
        )
        self.alert_logger = alert_logger

    def set_alert_logger(self, alert_logger: Any):
        self.alert_logger = alert_logger

    @staticmethod
    def _draw_boxes(frame_bgr: np.ndarray, boxes: np.ndarray, probs: np.ndarray) -> np.ndarray:
        vis = frame_bgr.copy()
        for box, p in zip(boxes, probs):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                vis, f"face {float(p):.2f}",
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1
            )
        return vis

    def detect(self, frame_bgr: np.ndarray, return_vis: bool = False) -> Dict[str, Any]:
        if frame_bgr is None or frame_bgr.size == 0:
            return {"detector": self.name, "violation": False, "reason": "empty_frame", "meta": {}}

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        boxes, probs = self.detector.detect(rgb)

        if boxes is None or probs is None:
            return {
                "detector": self.name,
                "violation": False,
                "reason": "no_face",
                "meta": {"num_faces": 0, "num_high_conf": 0},
            }

        probs = np.array(probs, dtype=np.float32)
        boxes = np.array(boxes, dtype=np.float32)

        high_mask = probs >= float(self.cfg.face_prob_th)
        high_boxes = boxes[high_mask]
        high_probs = probs[high_mask]

        num_faces = int(len(boxes))
        num_high = int(len(high_boxes))

        is_multi = num_high >= int(self.cfg.min_faces_for_multi)

        meta = {
            "num_faces": num_faces,
            "num_high_conf": num_high,
            "face_prob_th": float(self.cfg.face_prob_th),
            "min_faces_for_multi": int(self.cfg.min_faces_for_multi),
            "device": str(self.device),
        }

        if is_multi:
            reason = f"multiple_faces:{num_high}"
            if self.alert_logger:
                self.alert_logger.log_alert("MULTIPLE_FACES", f"Detected {num_high} faces in single frame")
            if return_vis:
                meta["vis_bgr"] = self._draw_boxes(frame_bgr, high_boxes, high_probs)
        else:
            reason = "ok"

        return {"detector": self.name, "violation": bool(is_multi), "reason": reason, "meta": meta}
