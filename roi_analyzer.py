import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ROIResult:
    # Cropped images (in-memory only, originals untouched)
    img_crop_he: np.ndarray
    img_crop_le: np.ndarray

    # Boolean masks
    mask_al: np.ndarray
    mask_wl: np.ndarray
    mask_wr: np.ndarray

    # Geometry (for drawing rectangles)
    al_x: int
    al_y: int
    al_w: int
    al_h: int
    left_x: int
    right_x: int
    water_width: int

    # Means
    mean_al_he: float
    mean_wl_he: float
    mean_wr_he: float
    mean_al_le: float
    mean_wl_le: float
    mean_wr_le: float


def analyze(
    img_he: np.ndarray,
    img_le: np.ndarray,
    *,
    threshold: int,
    al_width: int,
    al_offset: int,
    gap: int,
    water_width: int,
    crop_top: int,
    crop_bottom: int,
) -> Optional[ROIResult]:
    """
    Crop, detect aluminum, build ROI masks, compute means.

    Returns None if no aluminum region is detected.
    """

    h, w = img_he.shape
    y1 = crop_top
    y2 = h - crop_bottom if crop_bottom > 0 else h

    if y2 <= y1:
        return None

    img_crop_he = img_he[y1:y2].copy()
    img_crop_le = img_le[y1:y2].copy()

    # Aluminum detection 
    mask_thresh = (img_crop_he < threshold).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask_thresh)

    if num_labels <= 1:
        return None

    largest  = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x        = int(stats[largest, cv2.CC_STAT_LEFT])
    y        = int(stats[largest, cv2.CC_STAT_TOP])
    rw       = int(stats[largest, cv2.CC_STAT_WIDTH])
    rh       = int(stats[largest, cv2.CC_STAT_HEIGHT])

    center_x = x + rw // 2 + al_offset
    rw       = al_width
    x        = max(0, center_x - rw // 2)
    if x + rw >= w:
        rw = w - x - 1

    # ROI masks 
    mask_al = np.zeros_like(img_crop_he, dtype=bool)
    mask_al[y:y+rh, x:x+rw] = True

    left_x  = max(0,             x - gap - water_width)
    right_x = min(w-water_width, x + rw + gap)

    mask_wl = np.zeros_like(img_crop_he, dtype=bool)
    mask_wl[y:y+rh, left_x:left_x+water_width] = True

    mask_wr = np.zeros_like(img_crop_he, dtype=bool)
    mask_wr[y:y+rh, right_x:right_x+water_width] = True

    # Means
    return ROIResult(
        img_crop_he=img_crop_he,
        img_crop_le=img_crop_le,
        mask_al=mask_al,
        mask_wl=mask_wl,
        mask_wr=mask_wr,
        al_x=x, al_y=y, al_w=rw, al_h=rh,
        left_x=left_x,
        right_x=right_x,
        water_width=water_width,
        mean_al_he=float(np.mean(img_crop_he[mask_al])),
        mean_wl_he=float(np.mean(img_crop_he[mask_wl])),
        mean_wr_he=float(np.mean(img_crop_he[mask_wr])),
        mean_al_le=float(np.mean(img_crop_le[mask_al])),
        mean_wl_le=float(np.mean(img_crop_le[mask_wl])),
        mean_wr_le=float(np.mean(img_crop_le[mask_wr])),
    )
