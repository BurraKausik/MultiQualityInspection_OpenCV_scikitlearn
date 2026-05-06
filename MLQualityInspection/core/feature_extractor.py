"""
core/feature_extractor.py
==========================
Extracts a rich feature vector from each part image using:
  - Geometric / contour features  (area, perimeter, circularity, bounding box)
  - Intensity statistics          (mean, std, min, max, percentiles)
  - Texture features              (LBP histogram, GLCM contrast)
  - Edge features                 (Canny edge density, gradient statistics)
  - HOG descriptor                (histogram of oriented gradients)
  - Hole / reference detection    (circle Hough transform)

Total feature vector: ~120 dimensions
"""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.measure import regionprops, label as sk_label
from typing import List, Optional
import warnings
warnings.filterwarnings('ignore')


class FeatureExtractor:

    HOG_CELLS    = 4       # cells per side for HOG
    LBP_RADIUS   = 3
    LBP_POINTS   = 24
    LBP_BINS     = 26

    def extract(self, img: np.ndarray) -> np.ndarray:
        """
        Extract full feature vector from a single grayscale image.
        Returns 1D numpy array (float32).
        """
        features = []
        features.extend(self._intensity_features(img))
        features.extend(self._edge_features(img))
        features.extend(self._contour_features(img))
        features.extend(self._texture_lbp(img))
        features.extend(self._hog_features(img))
        features.extend(self._hole_features(img))
        return np.array(features, dtype=np.float32)

    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """Extract features for a list of images. Returns (N, D) array."""
        return np.stack([self.extract(img) for img in images])

    # ── Intensity statistics ──────────────────────────────────────────────────
    def _intensity_features(self, img: np.ndarray) -> List[float]:
        flat = img.flatten().astype(np.float32)
        part_mask = img > 80   # approximate part region
        part_px   = img[part_mask].astype(np.float32) if part_mask.any() else flat

        return [
            float(np.mean(flat)),
            float(np.std(flat)),
            float(np.min(flat)),
            float(np.max(flat)),
            float(np.percentile(flat, 25)),
            float(np.percentile(flat, 75)),
            float(np.mean(part_px)),
            float(np.std(part_px)),
            float(np.percentile(part_px, 10)),
            float(np.percentile(part_px, 90)),
            float(part_mask.sum()) / (img.shape[0] * img.shape[1]),  # coverage ratio
        ]

    # ── Edge features ─────────────────────────────────────────────────────────
    def _edge_features(self, img: np.ndarray) -> List[float]:
        blurred = cv2.GaussianBlur(img, (5, 5), 1.0)
        edges   = cv2.Canny(blurred, 50, 150)
        sobelx  = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobely  = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        mag     = np.sqrt(sobelx**2 + sobely**2)

        # Edge density in different regions
        h, w = img.shape
        cx, cy = w//2, h//2
        r_inner = 40
        Y, X = np.ogrid[:h, :w]
        inner_mask = (X-cx)**2 + (Y-cy)**2 < r_inner**2

        edge_density_total = edges.sum() / (255 * h * w)
        edge_density_inner = edges[inner_mask].sum() / (255 * max(inner_mask.sum(), 1))
        edge_density_outer = edges[~inner_mask].sum() / (255 * max((~inner_mask).sum(), 1))

        return [
            edge_density_total,
            edge_density_inner,
            edge_density_outer,
            float(np.mean(mag)),
            float(np.std(mag)),
            float(np.max(mag)),
            float(np.percentile(mag, 90)),
            float((edges > 0).sum()),          # raw edge pixel count
        ]

    # ── Contour / geometric features ──────────────────────────────────────────
    def _contour_features(self, img: np.ndarray) -> List[float]:
        _, thresh = cv2.threshold(img, 80, 255, cv2.THRESH_BINARY)
        kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned   = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return [0.0] * 15

        main = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(main)
        peri = cv2.arcLength(main, True)
        circ = (4 * np.pi * area / (peri**2 + 1e-6))
        x, y, bw, bh = cv2.boundingRect(main)
        aspect      = bw / (bh + 1e-6)
        extent      = area / (bw * bh + 1e-6)
        hull        = cv2.convexHull(main)
        hull_area   = cv2.contourArea(hull)
        solidity    = area / (hull_area + 1e-6)

        # Moments for shape description
        M   = cv2.moments(main)
        hu  = cv2.HuMoments(M).flatten()
        hu_log = [-np.sign(h) * np.log10(abs(h) + 1e-10) for h in hu[:4]]

        return [
            area / (img.shape[0] * img.shape[1]),   # normalised area
            peri / img.shape[0],                      # normalised perimeter
            circ,                                     # circularity [0,1]
            aspect,                                   # bounding box aspect ratio
            extent,                                   # fill ratio
            solidity,                                 # hull solidity
            bw / img.shape[1],                        # relative width
            bh / img.shape[0],                        # relative height
            len(contours),                            # number of contours
            *hu_log,                                  # 4 Hu moments
            float(np.mean([cv2.contourArea(c) for c in contours]))  # avg contour area
        ]

    # ── LBP texture ───────────────────────────────────────────────────────────
    def _texture_lbp(self, img: np.ndarray) -> List[float]:
        lbp = local_binary_pattern(img, self.LBP_POINTS, self.LBP_RADIUS, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=self.LBP_BINS,
                                range=(0, self.LBP_BINS), density=True)
        return hist.tolist()

    # ── HOG descriptor ────────────────────────────────────────────────────────
    def _hog_features(self, img: np.ndarray) -> List[float]:
        img_resized = cv2.resize(img, (64, 64))
        feat = hog(img_resized,
                   orientations=8,
                   pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2),
                   transform_sqrt=True,
                   feature_vector=True)
        # Reduce dimensionality by averaging blocks
        n_keep = 36
        if len(feat) > n_keep:
            feat = np.array([np.mean(chunk) for chunk in
                             np.array_split(feat, n_keep)])
        return feat.tolist()

    # ── Reference hole detection ──────────────────────────────────────────────
    def _hole_features(self, img: np.ndarray) -> List[float]:
        blurred = cv2.GaussianBlur(img, (9, 9), 2)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT,
            dp=1.2, minDist=20,
            param1=60, param2=25,
            minRadius=5, maxRadius=15)

        n_holes = 0
        avg_r   = 0.0
        if circles is not None:
            c     = np.round(circles[0]).astype(int)
            n_holes = len(c)
            avg_r   = float(np.mean(c[:, 2]))

        return [
            float(n_holes),
            avg_r / 15.0,              # normalised avg radius
            float(n_holes == 4),       # expected 4 holes
            float(n_holes == 0),       # no holes at all
        ]
