from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.detection.face_detection import FaceDetector


@dataclass
class FacePresenceConfig:
    detection_interval: int = 1
    min_confidence: float = 0.8

    # For proctoring, typically "NO face" is the violation.
    violation_when_no_face: bool = True


class FacePresenceDetector:
    """
    Detects whether ANY face is present in the frame using your FaceDetector.

    - If violation_when_no_face=True:
        violation=True means "face missing" (cheating signal)
      else:
        violation=True means "face present" (trigger signal)
    """
    name = "face_presence"

    def __init__(self, cfg: FacePresenceConfig):
        self.cfg = cfg

        config = {
            "detection": {
                "face": {
                    "detection_interval": cfg.detection_interval,
                    "min_confidence": cfg.min_confidence,
                }
            }
        }
        self.face_detector = FaceDetector(config)
        self.face_detector.set_alert_logger(None)

    def detect(self, frame_bgr: np.ndarray, return_vis: bool = False) -> Dict[str, Any]:
        """
        Returns:
        {
          "detector": "face_presence",
          "violation": bool,
          "reason": str,
          "meta": {..., optionally "vis_bgr": np.ndarray if return_vis and trigger}
        }
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return {"detector": self.name, "violation": False, "reason": "empty_frame", "meta": {}}

        has_face = bool(self.face_detector.detect_face(frame_bgr))

        # Interpret violation based on your proctoring preference
        violation = (not has_face) if self.cfg.violation_when_no_face else has_face

        reason = "ok"
        if violation:
            reason = "no_face" if self.cfg.violation_when_no_face else "face_present"

        meta = {
            "has_face": has_face,
            "min_confidence": float(self.cfg.min_confidence),
            "violation_when_no_face": bool(self.cfg.violation_when_no_face),
        }

        # Only attach visualization if requested AND it triggered
        if return_vis and violation:
            meta["vis_bgr"] = frame_bgr.copy()

        return {"detector": self.name, "violation": bool(violation), "reason": reason, "meta": meta}


# -----------------------------
# Folder runner: print all, plot ONLY triggers (4 per row)
# -----------------------------
def run_face_presence_folder(
    detector: FacePresenceDetector,
    folder: str,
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

    triggered: List[Tuple[str, np.ndarray]] = []

    for fname in files:
        path = os.path.join(folder, fname)
        frame = cv2.imread(path)
        if frame is None:
            print(f"{fname}\tFalse\t(read_failed)")
            continue

        out = detector.detect(frame, return_vis=True)
        trig = bool(out["violation"])
        print(f"{fname}\t{trig}")

        if trig and "vis_bgr" in out["meta"]:
            vis_rgb = cv2.cvtColor(out["meta"]["vis_bgr"], cv2.COLOR_BGR2RGB)
            triggered.append((fname, vis_rgb))

    if not triggered:
        print("\nNo triggered cases to display ✅")
        return

    n = len(triggered)
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(4 * cols, 4 * rows))

    for i, (fname, img_rgb) in enumerate(triggered, start=1):
        ax = plt.subplot(rows, cols, i)
        ax.imshow(img_rgb)
        ax.axis("off")
        ax.set_title(fname, fontsize=9)

    for j in range(n + 1, rows * cols + 1):
        ax = plt.subplot(rows, cols, j)
        ax.axis("off")

    plt.tight_layout()
    plt.show()
