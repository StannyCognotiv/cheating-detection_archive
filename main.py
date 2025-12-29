from __future__ import annotations

import base64
import os
import threading
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.detection.face_detection import FaceDetector
from src.detection.multi_face import MultiFaceDetector

import mediapipe as mp
from src.detection.eye_tracking import EyeTracker

from ultralytics import YOLO


def decode_image_bytes_to_bgr(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("empty bytes")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # BGR
    if frame is None or frame.size == 0:
        raise ValueError("imdecode failed")
    return frame


def bgr_to_base64_jpg(frame_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("jpg encode failed")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


@dataclass
class FacePresenceConfig:
    detection_interval: int = 1
    min_confidence: float = 0.8
    violation_when_no_face: bool = True


class FacePresenceDetector:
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

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        if frame_bgr is None or frame_bgr.size == 0:
            return {"detector": self.name, "violation": False, "reason": "empty_frame", "meta": {}}

        has_face = bool(self.face_detector.detect_face(frame_bgr))
        violation = (not has_face) if self.cfg.violation_when_no_face else has_face

        reason = "ok"
        if violation:
            reason = "no_face" if self.cfg.violation_when_no_face else "face_present"

        meta = {
            "has_face": has_face,
            "min_confidence": float(self.cfg.min_confidence),
            "violation_when_no_face": bool(self.cfg.violation_when_no_face),
        }
        return {"detector": self.name, "violation": bool(violation), "reason": reason, "meta": meta}


@dataclass
class MultiHumanConfig:
    alert_threshold: int = 1

    yolo_ckpt: str = "models/yolov8n.pt"
    yolo_conf: float = 0.55
    yolo_iou: float = 0.50
    yolo_imgsz: int = 1280

    face_prob_th: float = 0.90
    min_humans_for_multi: int = 2

    dedup_iou_th: float = 0.60
    separate_iou_th: float = 0.20
    min_person_area_frac: float = 0.02


class DummyLogger:
    def log_alert(self, code, msg):
        pass


class MultiHumanDetector:
    name = "multi_human"

    def __init__(self, cfg: MultiHumanConfig, logger: Optional[Any] = None):
        self.cfg = cfg
        self.yolo = YOLO(cfg.yolo_ckpt)
        self._lock = threading.Lock()  # guard model forward

        mf_cfg = {"detection": {"multi_face": {"alert_threshold": cfg.alert_threshold}}}
        self.multi_face = MultiFaceDetector(mf_cfg)
        self.multi_face.set_alert_logger(logger if logger is not None else DummyLogger())

    def _yolo_person_boxes(self, frame_bgr: np.ndarray) -> Tuple[List[List[float]], List[float]]:
        with self._lock:
            res = self.yolo(
                frame_bgr,
                classes=[0],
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

    def _dedup_person_boxes(self, boxes: List[List[float]], confs: List[float]) -> Tuple[List[List[float]], List[float]]:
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

        for box, c in zip(person_boxes, person_confs):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"person {c:.2f}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        for box, p in zip(face_boxes, face_probs):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(vis, f"face {p:.2f}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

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

                combined_count = 1 + extra
            else:
                combined_count = person_count

            is_multi = combined_count >= self.cfg.min_humans_for_multi

        meta: Dict[str, Any] = {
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


@dataclass
class EyeLookingAwayConfig:
    gaze_threshold: float = 2
    blink_threshold: float = 0.22
    gaze_sensitivity: float = 15
    consecutive_frames: int = 1

    gaze_norm_th: float = 0.20
    gaze_norm_margin: float = 0.05

    yaw_away_deg: float = 30.0
    pitch_down_away_deg: float = 25.0
    pitch_up_away_deg: float = 30.0

    require_both_gaze_and_pose: bool = False
    min_interocular_px: float = 28.0

    yaw_margin_deg: float = 5.0
    yaw_margin_mult_when_unreliable: float = 2.0

    yaw_near_th_deg: float = 2.0
    yaw_near_requires_horiz_norm: float = 0.20

    pitch_margin_deg: float = 3.0
    flip_pitch: bool = True

    pitch_down_away_deg_when_unreliable: float = 20.0
    pitch_down_away_deg_when_severe_unreliable: float = 18.0
    pitch_abs_away_deg_when_unreliable: float = 20.0
    pitch_abs_away_deg_when_severe_unreliable: float = 18.0
    eyes_severe_unreliable_factor: float = 0.75

    iris_gaze_x_th: float = 0.18
    iris_gaze_x_margin: float = 0.04
    iris_gaze_y_down_th: float = 0.35
    iris_gaze_y_up_th: float = 0.40

    iris_requires_reliable_ear: bool = True
    iris_allow_when_unreliable_nonsevere: bool = True
    iris_soft_margin: float = 0.02
    iris_soft_max_lr_diff: float = 0.12
    iris_unreliable_max_lr_diff: float = 0.10

    yaw_moderate_deg_when_unreliable: float = 20.0
    yaw_moderate_requires_horiz_norm: float = 0.17
    yaw_moderate_requires_eye_width_ratio: float = 1.25
    yaw_moderate_min_interocular_px: float = 70.0

    face_mesh_min_detection_conf: float = 0.5
    face_mesh_refine_landmarks: bool = True


class EyeLookingAwayDetector:
    name = "eye_looking_away"

    LEFT_EYE_INDICES  = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_INNER = 362

    LEFT_EYE_UPPER = 159
    LEFT_EYE_LOWER = 145
    RIGHT_EYE_UPPER = 386
    RIGHT_EYE_LOWER = 374

    NOSE_TIP_IDX = 4

    LEFT_IRIS = [468, 469, 470, 471, 472]
    RIGHT_IRIS = [473, 474, 475, 476, 477]

    def __init__(self, cfg: EyeLookingAwayConfig):
        self.cfg = cfg

        config = {
            "detection": {
                "eyes": {
                    "gaze_threshold": cfg.gaze_threshold,
                    "blink_threshold": cfg.blink_threshold,
                    "gaze_sensitivity": cfg.gaze_sensitivity,
                    "consecutive_frames": cfg.consecutive_frames,
                }
            }
        }
        self.eye_tracker = EyeTracker(config)
        self.eye_tracker.set_alert_logger(None)

        self._lock = threading.Lock()
        self.eye_tracker.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=bool(cfg.face_mesh_refine_landmarks),
            min_detection_confidence=float(cfg.face_mesh_min_detection_conf),
        )

    def __del__(self):
        try:
            fm = getattr(self.eye_tracker, "face_mesh", None)
            if fm is not None:
                fm.close()
        except Exception:
            pass

    @staticmethod
    def _wrap_deg(a: float) -> float:
        return (a + 180.0) % 360.0 - 180.0

    @classmethod
    def _fold_deg(cls, a: float) -> float:
        a = cls._wrap_deg(a)
        if abs(a) > 90.0:
            a = np.sign(a) * (180.0 - abs(a))
        return float(a)

    @staticmethod
    def _calculate_ear(eye_points: np.ndarray) -> float:
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        C = np.linalg.norm(eye_points[0] - eye_points[3])
        if C <= 1e-6:
            return 0.0
        return float((A + B) / (2.0 * C))

    @staticmethod
    def _pt(lm, idx: int, w: int, h: int) -> np.ndarray:
        return np.array([lm.landmark[idx].x * w, lm.landmark[idx].y * h], dtype=np.float32)

    def _estimate_head_pose_degrees(self, face_landmarks, w: int, h: int) -> Optional[Tuple[float, float, float]]:
        idxs = [1, 152, 33, 263, 61, 291]
        image_points = np.array(
            [(face_landmarks.landmark[i].x * w, face_landmarks.landmark[i].y * h) for i in idxs],
            dtype=np.float64,
        )
        model_points = np.array(
            [
                (0.0, 0.0, 0.0),
                (0.0, -330.0, -65.0),
                (-225.0, 170.0, -135.0),
                (225.0, 170.0, -135.0),
                (-150.0, -150.0, -125.0),
                (150.0, -150.0, -125.0),
            ],
            dtype=np.float64,
        )

        focal_length = w
        center = (w / 2.0, h / 2.0)
        camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, _tvec = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return None

        R, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(R)
        pitch_deg, yaw_deg, roll_deg = float(angles[0]), float(angles[1]), float(angles[2])

        pitch_deg = self._fold_deg(pitch_deg)
        yaw_deg   = self._fold_deg(yaw_deg)
        roll_deg  = self._fold_deg(roll_deg)

        if bool(self.cfg.flip_pitch):
            pitch_deg = -pitch_deg

        return yaw_deg, pitch_deg, roll_deg

    def _iris_gaze(self, lm, w: int, h: int, eye_ratio: float) -> Tuple[bool, str, Dict[str, float]]:
        meta: Dict[str, float] = {}

        if not bool(self.cfg.face_mesh_refine_landmarks):
            return False, "iris_unavailable", meta

        blink_th = float(self.cfg.blink_threshold)
        severe_th = blink_th * float(self.cfg.eyes_severe_unreliable_factor)
        eyes_unreliable = eye_ratio < blink_th
        eyes_severe = eye_ratio < severe_th

        if eyes_severe:
            return False, "iris_suppressed_severe_unreliable", meta

        unreliable_mode = False
        if eyes_unreliable:
            if bool(self.cfg.iris_requires_reliable_ear) and not bool(self.cfg.iris_allow_when_unreliable_nonsevere):
                return False, "iris_suppressed_unreliable_ear", meta
            unreliable_mode = True

        try:
            l_out = self._pt(lm, self.LEFT_EYE_OUTER, w, h)
            l_in  = self._pt(lm, self.LEFT_EYE_INNER, w, h)
            r_out = self._pt(lm, self.RIGHT_EYE_OUTER, w, h)
            r_in  = self._pt(lm, self.RIGHT_EYE_INNER, w, h)

            l_up = self._pt(lm, self.LEFT_EYE_UPPER, w, h)
            l_lo = self._pt(lm, self.LEFT_EYE_LOWER, w, h)
            r_up = self._pt(lm, self.RIGHT_EYE_UPPER, w, h)
            r_lo = self._pt(lm, self.RIGHT_EYE_LOWER, w, h)

            l_iris = np.mean(np.array([self._pt(lm, i, w, h) for i in self.LEFT_IRIS], dtype=np.float32), axis=0)
            r_iris = np.mean(np.array([self._pt(lm, i, w, h) for i in self.RIGHT_IRIS], dtype=np.float32), axis=0)

            l_w = float(np.linalg.norm(l_out - l_in))
            r_w = float(np.linalg.norm(r_out - r_in))
            l_h = float(abs(l_lo[1] - l_up[1]))
            r_h = float(abs(r_lo[1] - r_up[1]))
            if l_w < 1e-3 or r_w < 1e-3 or l_h < 1e-3 or r_h < 1e-3:
                return False, "iris_bad_geometry", meta

            l_mid = (l_out + l_in) / 2.0
            r_mid = (r_out + r_in) / 2.0

            l_x = float((l_iris[0] - l_mid[0]) / l_w)
            r_x = float((r_iris[0] - r_mid[0]) / r_w)
            x_avg = float((l_x + r_x) / 2.0)
            x_max = float(max(abs(l_x), abs(r_x)))
            x_diff = float(abs(l_x - r_x))

            l_y = float((l_iris[1] - l_mid[1]) / l_h)
            r_y = float((r_iris[1] - r_mid[1]) / r_h)
            y_avg = float((l_y + r_y) / 2.0)

            meta.update({
                "iris_unreliable_mode": float(1.0 if unreliable_mode else 0.0),
                "iris_x_left": l_x,
                "iris_x_right": r_x,
                "iris_x_avg": x_avg,
                "iris_x_max_abs": x_max,
                "iris_x_lr_diff": x_diff,
                "iris_y_left": l_y,
                "iris_y_right": r_y,
                "iris_y_avg": y_avg,
            })

            if unreliable_mode and x_diff > float(self.cfg.iris_unreliable_max_lr_diff):
                return False, "iris_rejected_asymmetric_unreliable", meta

            x_hard = float(self.cfg.iris_gaze_x_th) + float(self.cfg.iris_gaze_x_margin)
            if x_avg > x_hard:
                return True, "iris_gaze=right", meta
            if x_avg < -x_hard:
                return True, "iris_gaze=left", meta

            if not unreliable_mode:
                th = float(self.cfg.iris_gaze_x_th)
                soft_margin = float(self.cfg.iris_soft_margin)
                if x_diff <= float(self.cfg.iris_soft_max_lr_diff):
                    same_dir = (np.sign(l_x) == np.sign(r_x)) and (np.sign(x_avg) != 0)
                    if same_dir:
                        if (abs(x_avg) >= (th - soft_margin)) and (x_max >= th):
                            return True, ("iris_gaze=right_soft" if x_avg > 0 else "iris_gaze=left_soft"), meta

            if y_avg > float(self.cfg.iris_gaze_y_down_th):
                return True, "iris_gaze=down", meta
            if y_avg < -float(self.cfg.iris_gaze_y_up_th):
                return True, "iris_gaze=up", meta

            return False, "iris_gaze=center", meta
        except Exception:
            return False, "iris_exception", meta

    def detect(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        if frame_bgr is None or frame_bgr.size == 0:
            return {"detector": self.name, "violation": False, "reason": "empty_frame", "meta": {}}

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        with self._lock:
            results = self.eye_tracker.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {
                "detector": self.name,
                "violation": False,
                "reason": "no_face_mesh",
                "meta": {"gaze_direction": None, "eye_ratio": None, "yaw_deg": None, "pitch_deg": None, "roll_deg": None},
            }

        lm = results.multi_face_landmarks[0]

        left_eye = np.array([(lm.landmark[i].x * w, lm.landmark[i].y * h) for i in self.LEFT_EYE_INDICES], dtype=np.float32)
        right_eye = np.array([(lm.landmark[i].x * w, lm.landmark[i].y * h) for i in self.RIGHT_EYE_INDICES], dtype=np.float32)
        eye_ratio = float((self._calculate_ear(left_eye) + self._calculate_ear(right_eye)) / 2.0)

        blink_th = float(self.cfg.blink_threshold)
        eyes_unreliable = eye_ratio < blink_th
        eyes_severe_unreliable = eye_ratio < (blink_th * float(self.cfg.eyes_severe_unreliable_factor))

        left_outer = self._pt(lm, self.LEFT_EYE_OUTER, w, h)
        right_outer = self._pt(lm, self.RIGHT_EYE_OUTER, w, h)
        interocular_px = float(np.linalg.norm(right_outer - left_outer))

        if interocular_px < float(self.cfg.min_interocular_px):
            return {
                "detector": self.name,
                "violation": False,
                "reason": "face_too_small",
                "meta": {
                    "interocular_px": float(interocular_px),
                    "min_interocular_px": float(self.cfg.min_interocular_px),
                    "eye_ratio": eye_ratio,
                    "eyes_unreliable": bool(eyes_unreliable),
                    "eyes_severe_unreliable": bool(eyes_severe_unreliable),
                },
            }

        left_inner = self._pt(lm, self.LEFT_EYE_INNER, w, h)
        right_inner = self._pt(lm, self.RIGHT_EYE_INNER, w, h)
        left_eye_w = float(np.linalg.norm(left_outer - left_inner))
        right_eye_w = float(np.linalg.norm(right_outer - right_inner))
        eye_w_ratio = float(max(left_eye_w, right_eye_w) / max(1e-6, min(left_eye_w, right_eye_w)))

        nose = self._pt(lm, self.NOSE_TIP_IDX, w, h)
        eye_center = (np.mean(left_eye, axis=0) + np.mean(right_eye, axis=0)) / 2.0
        horiz_px = float(eye_center[0] - nose[0])
        horiz_norm = float(horiz_px / interocular_px)

        gaze_away = False
        gaze_reason = "gaze_center"
        gaze_direction = "center"
        iris_meta: Dict[str, float] = {}

        iris_away, iris_reason, iris_meta = self._iris_gaze(lm, w, h, eye_ratio)
        if iris_reason.startswith("iris_gaze="):
            gaze_reason = iris_reason
            gaze_away = bool(iris_away)
            if "left" in iris_reason:
                gaze_direction = "left"
            elif "right" in iris_reason:
                gaze_direction = "right"
            elif "down" in iris_reason:
                gaze_direction = "down"
            elif "up" in iris_reason:
                gaze_direction = "up"
        else:
            th_norm = float(self.cfg.gaze_norm_th)
            margin = float(self.cfg.gaze_norm_margin)
            if eyes_unreliable:
                gaze_reason = "eyes_unreliable"
            else:
                if horiz_norm < -(th_norm + margin):
                    gaze_direction = "left"
                    gaze_away = True
                    gaze_reason = "proxy_gaze=left"
                elif horiz_norm > (th_norm + margin):
                    gaze_direction = "right"
                    gaze_away = True
                    gaze_reason = "proxy_gaze=right"

        yaw_deg = pitch_deg = roll_deg = None
        head_pose_away = False
        head_pose_reason = None

        yaw_trigger = yaw_near_trigger = False
        pitch_down_trigger = pitch_up_trigger = abs_pitch_trigger = False
        yaw_th = None
        pitch_down_th = None
        pitch_up_th = None
        yaw_moderate_trigger = False

        pose = self._estimate_head_pose_degrees(lm, w, h)
        if pose is not None:
            yaw_deg, pitch_deg, roll_deg = pose

            yaw_margin = float(self.cfg.yaw_margin_deg)
            if eyes_unreliable:
                yaw_margin *= float(self.cfg.yaw_margin_mult_when_unreliable)
            yaw_th = float(self.cfg.yaw_away_deg) + yaw_margin
            yaw_abs = abs(float(yaw_deg))
            yaw_trigger = yaw_abs > yaw_th

            yaw_near_trigger = (yaw_abs >= (yaw_th - float(self.cfg.yaw_near_th_deg))) and (
                abs(float(horiz_norm)) >= float(self.cfg.yaw_near_requires_horiz_norm)
            )

            pitch_margin = float(self.cfg.pitch_margin_deg)
            pitch_down_th = float(self.cfg.pitch_down_away_deg) + pitch_margin
            pitch_up_th   = float(self.cfg.pitch_up_away_deg) + pitch_margin

            if eyes_severe_unreliable:
                pitch_down_th = float(self.cfg.pitch_down_away_deg_when_severe_unreliable)
            elif eyes_unreliable:
                pitch_down_th = float(self.cfg.pitch_down_away_deg_when_unreliable)

            pitch_down_trigger = float(pitch_deg) > pitch_down_th
            pitch_up_trigger   = float(pitch_deg) < -pitch_up_th

            if eyes_severe_unreliable:
                abs_pitch_trigger = abs(float(pitch_deg)) >= float(self.cfg.pitch_abs_away_deg_when_severe_unreliable)
            elif eyes_unreliable:
                abs_pitch_trigger = abs(float(pitch_deg)) >= float(self.cfg.pitch_abs_away_deg_when_unreliable)

            if eyes_unreliable and (interocular_px >= float(self.cfg.yaw_moderate_min_interocular_px)):
                if yaw_abs >= float(self.cfg.yaw_moderate_deg_when_unreliable):
                    corroborate = (
                        abs(float(horiz_norm)) >= float(self.cfg.yaw_moderate_requires_horiz_norm)
                        or eye_w_ratio >= float(self.cfg.yaw_moderate_requires_eye_width_ratio)
                    )
                    if corroborate:
                        yaw_moderate_trigger = True

            head_pose_away = bool(
                yaw_trigger
                or yaw_near_trigger
                or yaw_moderate_trigger
                or pitch_down_trigger
                or pitch_up_trigger
                or abs_pitch_trigger
            )

            if yaw_trigger:
                head_pose_reason = "pose_yaw"
            elif yaw_near_trigger:
                head_pose_reason = "pose_yaw_near"
            elif yaw_moderate_trigger:
                head_pose_reason = "pose_yaw_moderate_confirmed"
            elif pitch_down_trigger:
                head_pose_reason = "pose_pitch_down"
            elif pitch_up_trigger:
                head_pose_reason = "pose_pitch_up"
            elif abs_pitch_trigger:
                head_pose_reason = "pose_abs_pitch"

        looking_away = (gaze_away and head_pose_away) if self.cfg.require_both_gaze_and_pose else (gaze_away or head_pose_away)

        reasons = []
        if gaze_away:
            reasons.append(gaze_reason)
        if head_pose_away:
            reasons.append(head_pose_reason or "head_pose_away")
        if looking_away and (not gaze_away) and eyes_unreliable:
            reasons.append("eyes_unreliable")
        if self.cfg.require_both_gaze_and_pose:
            reasons.append("mode=both")

        meta: Dict[str, Any] = {
            "gaze_direction": gaze_direction,
            "horiz_px": horiz_px,
            "horiz_norm": horiz_norm,

            "eye_ratio": eye_ratio,
            "blink_threshold": blink_th,
            "eyes_unreliable": bool(eyes_unreliable),
            "eyes_severe_unreliable": bool(eyes_severe_unreliable),
            "eyes_severe_unreliable_factor": float(self.cfg.eyes_severe_unreliable_factor),

            "interocular_px": float(interocular_px),
            "min_interocular_px": float(self.cfg.min_interocular_px),

            "left_eye_w": left_eye_w,
            "right_eye_w": right_eye_w,
            "eye_w_ratio": eye_w_ratio,

            "yaw_deg": yaw_deg,
            "pitch_deg": pitch_deg,
            "roll_deg": roll_deg,
            "flip_pitch": bool(self.cfg.flip_pitch),

            "require_both_gaze_and_pose": bool(self.cfg.require_both_gaze_and_pose),
            "face_mesh_static_image_mode": True,
            "face_mesh_min_detection_conf": float(self.cfg.face_mesh_min_detection_conf),
            "face_mesh_refine_landmarks": bool(self.cfg.face_mesh_refine_landmarks),
        }
        if iris_meta:
            meta.update(iris_meta)

        return {
            "detector": self.name,
            "violation": bool(looking_away),
            "reason": ",".join(reasons) if reasons else "ok",
            "meta": meta,
        }


@dataclass
class ProhibitedItemsConfig:
    yolo_ckpt: str = "models/yolov8n.pt"
    conf: float = 0.30
    iou: float = 0.50
    imgsz: int = 1280
    phone_class_id: int = 67
    min_box_area_frac: float = 0.002
    topk: int = 3


class ProhibitedItemsDetector:
    name = "prohibited_items"

    def __init__(self, cfg: ProhibitedItemsConfig | None = None):
        self.cfg = cfg or ProhibitedItemsConfig()
        self.model = YOLO(self.cfg.yolo_ckpt)
        self._lock = threading.Lock()  # guard model forward

    def _filter_boxes(
        self,
        xyxy: np.ndarray,
        confs: np.ndarray,
        img_h: int,
        img_w: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if xyxy.size == 0:
            return xyxy, confs

        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        min_area = self.cfg.min_box_area_frac * float(img_h * img_w)

        keep = areas >= min_area
        xyxy = xyxy[keep]
        confs = confs[keep]

        if xyxy.size == 0:
            return xyxy, confs

        order = np.argsort(-confs)[: self.cfg.topk]
        return xyxy[order], confs[order]

    def detect(self, frame_bgr: np.ndarray, return_vis: bool = False) -> Dict[str, Any]:
        if frame_bgr is None or frame_bgr.size == 0:
            return {"detector": self.name, "violation": False, "reason": "empty_frame", "meta": {}}

        h, w = frame_bgr.shape[:2]

        with self._lock:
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
            meta["vis_bgr"] = res.plot()

        return {
            "detector": self.name,
            "violation": bool(phone_detected),
            "reason": "phone_detected" if phone_detected else "ok",
            "meta": meta,
        }


class DetectorResult(BaseModel):
    detector: str
    violation: bool
    reason: str
    meta: Dict[str, Any] = Field(default_factory=dict)


class CombinedDetectResponse(BaseModel):
    violation: bool
    reasons: List[str] = Field(default_factory=list)
    results: List[DetectorResult] = Field(default_factory=list)

    multi_human_annotated_b64jpg: Optional[str] = None
    prohibited_items_annotated_b64jpg: Optional[str] = None


app = FastAPI(title="Cheating Detection For Single Frame Images", version="3.0.0")

cors_origins = os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in cors_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FACE_CFG = FacePresenceConfig(
    detection_interval=int(os.getenv("FACE_DET_INTERVAL", "1")),
    min_confidence=float(os.getenv("FACE_MIN_CONF", "0.8")),
    violation_when_no_face=os.getenv("VIOLATION_WHEN_NO_FACE", "true").lower() in ("1", "true", "yes", "y"),
)

MULTI_CFG = MultiHumanConfig(
    alert_threshold=int(os.getenv("MULTI_ALERT_THRESHOLD", "1")),
    yolo_ckpt=os.getenv("YOLO_CKPT", "models/yolov8n.pt"),
    yolo_conf=float(os.getenv("YOLO_CONF", "0.55")),
    yolo_iou=float(os.getenv("YOLO_IOU", "0.50")),
    yolo_imgsz=int(os.getenv("YOLO_IMGSZ", "1280")),
    face_prob_th=float(os.getenv("FACE_PROB_TH", "0.90")),
    min_humans_for_multi=int(os.getenv("MIN_HUMANS_FOR_MULTI", "2")),
    dedup_iou_th=float(os.getenv("DEDUP_IOU_TH", "0.60")),
    separate_iou_th=float(os.getenv("SEPARATE_IOU_TH", "0.20")),
    min_person_area_frac=float(os.getenv("MIN_PERSON_AREA_FRAC", "0.02")),
)

EYE_CFG = EyeLookingAwayConfig(
    require_both_gaze_and_pose=os.getenv("EYE_REQUIRE_BOTH", "false").lower() in ("1", "true", "yes", "y"),
    face_mesh_min_detection_conf=float(os.getenv("EYE_FM_MIN_CONF", "0.5")),
    face_mesh_refine_landmarks=os.getenv("EYE_FM_REFINE", "true").lower() in ("1", "true", "yes", "y"),
)

PROHIB_CFG = ProhibitedItemsConfig(
    yolo_ckpt=os.getenv("PROHIB_YOLO_CKPT", "models/yolov8n.pt"),
    conf=float(os.getenv("PROHIB_CONF", "0.30")),
    iou=float(os.getenv("PROHIB_IOU", "0.50")),
    imgsz=int(os.getenv("PROHIB_IMGSZ", "1280")),
    phone_class_id=int(os.getenv("PROHIB_PHONE_CLASS_ID", "67")),
    min_box_area_frac=float(os.getenv("PROHIB_MIN_BOX_AREA_FRAC", "0.002")),
    topk=int(os.getenv("PROHIB_TOPK", "3")),
)

FACE_DET = FacePresenceDetector(FACE_CFG)
MULTI_DET = MultiHumanDetector(MULTI_CFG)
EYE_DET = EyeLookingAwayDetector(EYE_CFG)
PROHIB_DET = ProhibitedItemsDetector(PROHIB_CFG)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "detectors": [
            {"name": FACE_DET.name, "config": asdict(FACE_CFG)},
            {"name": MULTI_DET.name, "config": asdict(MULTI_CFG)},
            {"name": EYE_DET.name, "config": asdict(EYE_CFG)},
            {"name": PROHIB_DET.name, "config": asdict(PROHIB_CFG)},
        ],
    }


@app.post("/detect", response_model=CombinedDetectResponse)
async def detect(
    file: UploadFile = File(..., description="Single image frame (jpg/png/webp/bmp)"),
    return_annotated: bool = False,
) -> CombinedDetectResponse:
    """
    Runs ALL detectors on a single frame.
    If return_annotated=true:
      - returns multi_human_annotated_b64jpg when multi_human triggers
      - returns prohibited_items_annotated_b64jpg when prohibited_items triggers
    """
    try:
        image_bytes = await file.read()
        frame_bgr = decode_image_bytes_to_bgr(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image input: {e}")

    try:
        face_out = FACE_DET.detect(frame_bgr)
        eye_out = EYE_DET.detect(frame_bgr)

        multi_out = MULTI_DET.detect(frame_bgr, return_vis=return_annotated)
        prohib_out = PROHIB_DET.detect(frame_bgr, return_vis=return_annotated)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detector failure: {e}")

    results: List[DetectorResult] = []
    reasons: List[str] = []

    annotated_multi: Optional[str] = None
    annotated_prohib: Optional[str] = None

    for out in (face_out, multi_out, eye_out, prohib_out):
        det_name = str(out.get("detector", "unknown"))
        vio = bool(out.get("violation", False))
        reason = str(out.get("reason", "unknown"))
        meta = dict(out.get("meta", {}) or {})

        if return_annotated and vio:
            vis = meta.get("vis_bgr", None)
            if isinstance(vis, np.ndarray) and vis.size > 0:
                try:
                    b64 = bgr_to_base64_jpg(vis)
                    if det_name == "multi_human":
                        annotated_multi = b64
                    elif det_name == "prohibited_items":
                        annotated_prohib = b64
                except Exception:
                    pass

        meta.pop("vis_bgr", None)

        results.append(DetectorResult(detector=det_name, violation=vio, reason=reason, meta=meta))
        if vio:
            reasons.append(f"{det_name}: {reason}")

    overall_violation = any(r.violation for r in results)

    return CombinedDetectResponse(
        violation=overall_violation,
        reasons=reasons,
        results=results,
        multi_human_annotated_b64jpg=annotated_multi,
        prohibited_items_annotated_b64jpg=annotated_prohib,
    )

# for deployment, if dev, comment it out
# from mangum import Mangum
# handler = Mangum(app)
