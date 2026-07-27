import cv2
import numpy as np
from pathlib import Path
from typing import Any

from src.utils.image import to_gray, adaptive_canny_thresholds
from src.core.config import PreprocessingConfig

# BDT note aspect ratios (long side / short side):
# - Most denominations: ~2.15 to ~2.35
# - We allow 1.5..3.5 to tolerate perspective distortion in phone photos.
_MIN_ASPECT = 1.5
_MAX_ASPECT = 3.5

class BoundaryDetector:
    """Find the largest quadrilateral in an image (assumed to be the note)."""

    def __init__(self, config: PreprocessingConfig) -> None:
        pp = config
        self.gaussian_kernel = pp.gaussian_kernel
        self.gaussian_sigma = pp.gaussian_sigma
        self.canny_adaptive = pp.canny.adaptive
        self.canny_lower = pp.canny.lower
        self.canny_upper = pp.canny.upper
        self.min_area_ratio = pp.contour.min_area_ratio
        self.approx_epsilon = pp.contour.approx_epsilon

    def detect(self, image: np.ndarray) -> np.ndarray | None:
        """Return the 4 corner points of the note, or None if not found."""
        result = self._detect_by_threshold(image)
        if result is not None:
            return result
        return self._detect_by_canny(image)

    # ---------------- Stage 1 — threshold-based ----------------

    def _detect_by_threshold(self, image: np.ndarray) -> np.ndarray | None:
        """Otsu-threshold the grayscale image and find the largest note-shaped blob.

        Tries both the direct threshold and its inverse — this way it works
        whether the note is brighter than the background OR darker than it.
        """
        gray = to_gray(image)
        blurred = cv2.GaussianBlur(gray, self.gaussian_kernel, self.gaussian_sigma)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Close small gaps so the note becomes a solid region
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        for candidate in (thresh, cv2.bitwise_not(thresh)):
            closed = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
            result = self._largest_note_shaped_contour(closed, image.shape)
            if result is not None:
                return result
        return None

    def _largest_note_shaped_contour(self, binary: np.ndarray, image_shape) -> np.ndarray | None:
        """Return the largest contour with a note-like aspect ratio."""
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        image_area = image_shape[0] * image_shape[1]
        min_area = image_area * self.min_area_ratio

        # Sort by area, largest first
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if area < min_area:
                break

            rect = cv2.minAreaRect(cnt)  # ((cx, cy), (w, h), angle)
            (w, h) = rect[1]
            long_side, short_side = max(w, h), min(w, h)
            if short_side < 10:
                continue
            aspect = long_side / short_side
            if not (_MIN_ASPECT <= aspect <= _MAX_ASPECT):
                continue

            box = cv2.boxPoints(rect)
            return box.astype(int)

        return None

    # ---------------- Stage 2 — Canny fallback ----------------

    def _detect_by_canny(self, image: np.ndarray) -> np.ndarray | None:
        """Original Canny + approxPolyDP path — kept as fallback."""
        gray = to_gray(image)
        blurred = cv2.GaussianBlur(gray, self.gaussian_kernel, self.gaussian_sigma)

        if self.canny_adaptive:
            lower, upper = adaptive_canny_thresholds(blurred)
        else:
            lower, upper = self.canny_lower, self.canny_upper
        edges = cv2.Canny(blurred, lower, upper)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        image_area = image.shape[0] * image.shape[1]
        min_area = image_area * self.min_area_ratio

        for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
            area = cv2.contourArea(cnt)
            if area < min_area:
                break
            peri = cv2.arcLength(cnt, closed=True)
            approx = cv2.approxPolyDP(cnt, self.approx_epsilon * peri, closed=True)
            if len(approx) == 4:
                # Validate aspect ratio here too
                rect = cv2.minAreaRect(approx)
                w, h = rect[1]
                if min(w, h) < 10:
                    continue
                aspect = max(w, h) / min(w, h)
                if _MIN_ASPECT <= aspect <= _MAX_ASPECT:
                    return approx.reshape(4, 2)

        # Last-resort fallback — bounding rect of all significant contours
        big = [c for c in contours if cv2.contourArea(c) >= min_area]
        if not big:
            return None
        all_pts = np.vstack(big)
        rect = cv2.minAreaRect(all_pts)
        box = cv2.boxPoints(rect)
        return box.astype(int)