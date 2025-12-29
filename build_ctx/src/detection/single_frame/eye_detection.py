# src/detection/single_frame/eye_detection.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Tuple

import cv2
import numpy as np
import mediapipe as mp

from src.detection.eye_tracking import EyeTracker


class SingleFrameDetector(Protocol):
    name: str
    def detect(self, frame_bgr: np.ndarray) -> Dict[str, Any]: ...


@dataclass
class EyeLookingAwayConfig:
    # ---- legacy knobs (kept) ----
    gaze_threshold: float = 2
    blink_threshold: float = 0.22
    gaze_sensitivity: float = 15
    consecutive_frames: int = 1

    # ---- old proxy thresholds (eye-center vs nose) ----
    gaze_norm_th: float = 0.20
    gaze_norm_margin: float = 0.05

    # ---- head pose thresholds (degrees) ----
    yaw_away_deg: float = 30.0
    pitch_down_away_deg: float = 25.0
    pitch_up_away_deg: float = 30.0

    # ---- trigger mode ----
    require_both_gaze_and_pose: bool = False

    # ---- reliability guard ----
    min_interocular_px: float = 28.0

    # ---- yaw FP guards ----
    yaw_margin_deg: float = 5.0
    yaw_margin_mult_when_unreliable: float = 2.0

    # near-yaw catch
    yaw_near_th_deg: float = 2.0
    yaw_near_requires_horiz_norm: float = 0.20

    # ---- pitch tuning ----
    pitch_margin_deg: float = 3.0
    flip_pitch: bool = True

    pitch_down_away_deg_when_unreliable: float = 20.0
    pitch_down_away_deg_when_severe_unreliable: float = 18.0

    pitch_abs_away_deg_when_unreliable: float = 20.0
    pitch_abs_away_deg_when_severe_unreliable: float = 18.0

    eyes_severe_unreliable_factor: float = 0.75

    # ---- IRIS gaze (requires refine_landmarks=True) ----
    iris_gaze_x_th: float = 0.18
    iris_gaze_x_margin: float = 0.04
    iris_gaze_y_down_th: float = 0.35
    iris_gaze_y_up_th: float = 0.40

    iris_requires_reliable_ear: bool = True

    # allow iris when unreliable but non-severe
    iris_allow_when_unreliable_nonsevere: bool = True

    # Soft iris trigger (only allowed when eyes are reliable)
    iris_soft_margin: float = 0.02
    iris_soft_max_lr_diff: float = 0.12

    # Extra guard for unreliable-iris mode
    iris_unreliable_max_lr_diff: float = 0.10

    # ---- NEW: "moderate yaw" FN fix (FP-safe) ----
    # Only used when eyes are unreliable, and requires corroboration.
    yaw_moderate_deg_when_unreliable: float = 20.0
    yaw_moderate_requires_horiz_norm: float = 0.17
    yaw_moderate_requires_eye_width_ratio: float = 1.25
    yaw_moderate_min_interocular_px: float = 70.0  # only when face is large enough to trust geometry

    # ---- FaceMesh single-frame ----
    face_mesh_min_detection_conf: float = 0.5
    face_mesh_refine_landmarks: bool = True


class EyeLookingAwayDetector:
    name = "eye_looking_away"

    # Eye contour indices (for EAR)
    LEFT_EYE_INDICES  = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    # Corners + lids for iris normalization
    LEFT_EYE_OUTER = 33
    LEFT_EYE_INNER = 133
    RIGHT_EYE_OUTER = 263
    RIGHT_EYE_INNER = 362

    LEFT_EYE_UPPER = 159
    LEFT_EYE_LOWER = 145
    RIGHT_EYE_UPPER = 386
    RIGHT_EYE_LOWER = 374

    NOSE_TIP_IDX = 4

    # Iris landmark groups (FaceMesh refine_landmarks=True)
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

    def _estimate_head_pose_degrees(
        self, face_landmarks, w: int, h: int
    ) -> Optional[Tuple[float, float, float]]:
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

    def _iris_gaze(
        self,
        lm,
        w: int,
        h: int,
        eye_ratio: float,
    ) -> Tuple[bool, str, Dict[str, float]]:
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
        results = self.eye_tracker.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {
                "detector": self.name,
                "violation": False,
                "reason": "no_face_mesh",
                "meta": {"gaze_direction": None, "eye_ratio": None, "yaw_deg": None, "pitch_deg": None, "roll_deg": None},
            }

        lm = results.multi_face_landmarks[0]

        # ---- EAR ----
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

            # strict yaw rule (kept)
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

            "yaw_away_deg": float(self.cfg.yaw_away_deg),
            "yaw_margin_deg": float(self.cfg.yaw_margin_deg),
            "yaw_margin_mult_when_unreliable": float(self.cfg.yaw_margin_mult_when_unreliable),
            "yaw_th": yaw_th,
            "yaw_trigger": bool(yaw_trigger),
            "yaw_near_th_deg": float(self.cfg.yaw_near_th_deg),
            "yaw_near_requires_horiz_norm": float(self.cfg.yaw_near_requires_horiz_norm),
            "yaw_near_trigger": bool(yaw_near_trigger),

            "yaw_moderate_deg_when_unreliable": float(self.cfg.yaw_moderate_deg_when_unreliable),
            "yaw_moderate_requires_horiz_norm": float(self.cfg.yaw_moderate_requires_horiz_norm),
            "yaw_moderate_requires_eye_width_ratio": float(self.cfg.yaw_moderate_requires_eye_width_ratio),
            "yaw_moderate_min_interocular_px": float(self.cfg.yaw_moderate_min_interocular_px),
            "yaw_moderate_trigger": bool(yaw_moderate_trigger),

            "pitch_down_away_deg": float(self.cfg.pitch_down_away_deg),
            "pitch_up_away_deg": float(self.cfg.pitch_up_away_deg),
            "pitch_margin_deg": float(self.cfg.pitch_margin_deg),
            "pitch_down_th": pitch_down_th,
            "pitch_up_th": pitch_up_th,
            "pitch_down_trigger": bool(pitch_down_trigger),
            "pitch_up_trigger": bool(pitch_up_trigger),
            "abs_pitch_trigger": bool(abs_pitch_trigger),

            "iris_requires_reliable_ear": bool(self.cfg.iris_requires_reliable_ear),
            "iris_allow_when_unreliable_nonsevere": bool(self.cfg.iris_allow_when_unreliable_nonsevere),
            "iris_unreliable_max_lr_diff": float(self.cfg.iris_unreliable_max_lr_diff),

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
