"""
services/face_tracker.py
Uses MediaPipe Face Detection to track the speaker across frames,
then computes a smart vertical (9:16) crop that keeps the face centred.
"""
from pathlib import Path
from typing import Tuple, List

import cv2
import mediapipe as mp
import numpy as np

from backend.utils.logger import get_logger

logger = get_logger(__name__)

mp_face = mp.solutions.face_detection


def _detect_face_center(frame: np.ndarray, detector) -> Tuple[float, float] | None:
    """
    Run MediaPipe on a single BGR frame.
    Returns (cx_ratio, cy_ratio) — face centre as fractions of frame size,
    or None if no face found.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)
    if not results.detections:
        return None
    det = results.detections[0]  # take the most prominent face
    bb = det.location_data.relative_bounding_box
    cx = bb.xmin + bb.width / 2
    cy = bb.ymin + bb.height / 2
    return cx, cy


def get_crop_params(
    video_path: Path,
    target_w: int,
    target_h: int,
    sample_every_n_frames: int = 15,
) -> dict:
    """
    Sample frames from the video, detect face positions, and compute
    the median crop window for a 9:16 output.

    Returns:
      {
        "x": int,      # left edge of crop in source pixels
        "y": int,      # top edge of crop in source pixels
        "w": int,      # crop width in source pixels
        "h": int,      # crop height in source pixels
        "src_w": int,  # source frame width
        "src_h": int,  # source frame height
      }
    """
    cap = cv2.VideoCapture(str(video_path))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cx_list: List[float] = []
    cy_list: List[float] = []

    with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.4) as detector:
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every_n_frames == 0:
                result = _detect_face_center(frame, detector)
                if result:
                    cx_list.append(result[0])
                    cy_list.append(result[1])
            frame_idx += 1

    cap.release()

    # Median face position (robust to outliers)
    if cx_list:
        med_cx = float(np.median(cx_list))
        med_cy = float(np.median(cy_list))
    else:
        logger.warning("No face detected — using centre crop fallback")
        med_cx, med_cy = 0.5, 0.35  # slightly above centre

    # Determine crop dimensions maintaining 9:16 ratio
    aspect = target_w / target_h  # e.g. 1080/1920 = 0.5625
    crop_h = src_h
    crop_w = int(src_h * aspect)

    if crop_w > src_w:
        # Source is narrower than 9:16 — crop by height instead
        crop_w = src_w
        crop_h = int(src_w / aspect)

    # Position crop around median face centre
    cx_px = int(med_cx * src_w)
    cy_px = int(med_cy * src_h)

    x = cx_px - crop_w // 2
    y = cy_px - crop_h // 2

    # Clamp to frame boundaries
    x = max(0, min(x, src_w - crop_w))
    y = max(0, min(y, src_h - crop_h))

    logger.info(
        f"Crop params: x={x}, y={y}, w={crop_w}, h={crop_h} "
        f"(from {src_w}×{src_h} source, face at {med_cx:.2f},{med_cy:.2f})"
    )
    return {"x": x, "y": y, "w": crop_w, "h": crop_h, "src_w": src_w, "src_h": src_h}