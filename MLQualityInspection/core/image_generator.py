"""
core/image_generator.py
========================
Generates synthetic industrial part images with realistic defects.
Simulates a camera inspection station on a production line.

Part types:
  - Circular disc (e.g. stamped metal part)
  - Rectangular plate (e.g. PCB, sheet metal)

Defect types:
  - scratch     : linear surface damage
  - dent        : circular surface depression
  - contamination: foreign material blob
  - dimension   : part undersized or oversized
  - missing_hole: required feature absent
  - ok          : no defect (good part)
"""

import cv2
import numpy as np
import random
import math
from dataclasses import dataclass
from enum import Enum
from typing import Tuple, Optional


class DefectType(Enum):
    OK              = "ok"
    SCRATCH         = "scratch"
    DENT            = "dent"
    CONTAMINATION   = "contamination"
    DIMENSION       = "dimension"
    MISSING_HOLE    = "missing_hole"


@dataclass
class InspectionLabel:
    defect_type:  DefectType
    passed:       bool
    defect_desc:  str
    severity:     float   # 0.0 = none, 1.0 = severe


class PartImageGenerator:
    """
    Generates 256x256 grayscale images of industrial parts.
    Each call to generate() returns (image_array, label).
    """

    IMG_SIZE   = 256
    BG_COLOR   = 40       # dark background (conveyor)
    PART_COLOR = 190      # light grey metal part

    # Probability distribution of defect types during generation
    DEFECT_WEIGHTS = {
        DefectType.OK:            0.40,   # 40% good parts
        DefectType.SCRATCH:       0.15,
        DefectType.DENT:          0.15,
        DefectType.CONTAMINATION: 0.12,
        DefectType.DIMENSION:     0.10,
        DefectType.MISSING_HOLE:  0.08,
    }

    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def generate(self, defect_type: Optional[DefectType] = None,
                 part_type: str = "auto") -> Tuple[np.ndarray, InspectionLabel]:
        """
        Generate one part image.
        defect_type=None → random selection based on DEFECT_WEIGHTS
        part_type: 'disc' | 'plate' | 'auto'
        """
        if defect_type is None:
            defect_type = random.choices(
                list(self.DEFECT_WEIGHTS.keys()),
                weights=list(self.DEFECT_WEIGHTS.values())
            )[0]

        if part_type == "auto":
            part_type = random.choice(["disc", "plate"])

        img = self._make_background()

        if part_type == "disc":
            cx, cy, r = self._draw_disc(img)
            self._draw_reference_holes(img, cx, cy, r, defect_type)
        else:
            x1, y1, x2, y2 = self._draw_plate(img)
            cx, cy = (x1+x2)//2, (y1+y2)//2
            r = min(x2-x1, y2-y1) // 2
            self._draw_reference_holes(img, cx, cy, r*0.7, defect_type)

        # Apply dimension defect before surface defects
        if defect_type == DefectType.DIMENSION:
            img, label = self._apply_dimension(img, part_type)
        elif defect_type == DefectType.SCRATCH:
            img, label = self._apply_scratch(img)
        elif defect_type == DefectType.DENT:
            img, label = self._apply_dent(img)
        elif defect_type == DefectType.CONTAMINATION:
            img, label = self._apply_contamination(img)
        elif defect_type == DefectType.MISSING_HOLE:
            img, label = self._apply_missing_hole(img, cx, cy, r)
        else:
            label = InspectionLabel(DefectType.OK, True, "No defect detected", 0.0)

        # Add realistic camera noise
        img = self._add_noise(img)
        return img, label

    def generate_batch(self, n: int, seed: Optional[int] = None):
        """Generate n labelled images. Returns (images, labels) lists."""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        images, labels = [], []
        for _ in range(n):
            img, lbl = self.generate()
            images.append(img)
            labels.append(lbl)
        return images, labels

    # ── Background ─────────────────────────────────────────────────────────────
    def _make_background(self) -> np.ndarray:
        img = np.full((self.IMG_SIZE, self.IMG_SIZE), self.BG_COLOR, dtype=np.uint8)
        # Subtle conveyor texture
        for i in range(0, self.IMG_SIZE, 8):
            cv2.line(img, (0, i), (self.IMG_SIZE, i), self.BG_COLOR + 5, 1)
        return img

    # ── Part shapes ────────────────────────────────────────────────────────────
    def _draw_disc(self, img) -> Tuple[int, int, int]:
        cx = self.IMG_SIZE // 2 + random.randint(-8, 8)
        cy = self.IMG_SIZE // 2 + random.randint(-8, 8)
        r  = random.randint(80, 95)
        cv2.circle(img, (cx, cy), r, self.PART_COLOR, -1)
        # Edge bevel
        cv2.circle(img, (cx, cy), r, self.PART_COLOR - 30, 3)
        cv2.circle(img, (cx, cy), r - 4, self.PART_COLOR + 15, 2)
        # Surface texture gradient
        for dr in range(r - 10, r, 2):
            cv2.circle(img, (cx, cy), dr, self.PART_COLOR - 10, 1)
        return cx, cy, r

    def _draw_plate(self, img) -> Tuple[int, int, int, int]:
        w = random.randint(140, 170)
        h = random.randint(110, 140)
        x1 = (self.IMG_SIZE - w) // 2 + random.randint(-8, 8)
        y1 = (self.IMG_SIZE - h) // 2 + random.randint(-8, 8)
        x2, y2 = x1 + w, y1 + h
        cv2.rectangle(img, (x1, y1), (x2, y2), self.PART_COLOR, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), self.PART_COLOR - 30, 3)
        cv2.rectangle(img, (x1+4, y1+4), (x2-4, y2-4), self.PART_COLOR + 10, 1)
        return x1, y1, x2, y2

    def _draw_reference_holes(self, img, cx, cy, r, defect_type):
        """Bolt holes / reference features — omitted if defect is MISSING_HOLE."""
        if defect_type == DefectType.MISSING_HOLE:
            return
        hole_r  = 8
        offsets = [(0.55, 0.55), (-0.55, 0.55), (0.55, -0.55), (-0.55, -0.55)]
        for dx, dy in offsets:
            hx = int(cx + r * dx * 0.7)
            hy = int(cy + r * dy * 0.7)
            cv2.circle(img, (hx, hy), hole_r, self.BG_COLOR + 10, -1)
            cv2.circle(img, (hx, hy), hole_r, self.BG_COLOR, 2)

    # ── Defect applicators ─────────────────────────────────────────────────────
    def _apply_scratch(self, img) -> Tuple[np.ndarray, InspectionLabel]:
        n_scratches = random.randint(1, 3)
        severity    = 0.0
        for _ in range(n_scratches):
            angle  = random.uniform(0, math.pi)
            length = random.randint(30, 90)
            cx     = random.randint(80, 175)
            cy     = random.randint(80, 175)
            ex     = int(cx + length * math.cos(angle))
            ey     = int(cy + length * math.sin(angle))
            width  = random.randint(1, 3)
            bright = random.randint(220, 255)
            cv2.line(img, (cx, cy), (ex, ey), bright, width)
            # Shadow
            cv2.line(img, (cx+1, cy+1), (ex+1, ey+1), self.BG_COLOR + 20, 1)
            severity = max(severity, length / 90.0)
        desc = f"{n_scratches} scratch(es) detected — length severity {severity:.0%}"
        return img, InspectionLabel(DefectType.SCRATCH, False, desc, severity)

    def _apply_dent(self, img) -> Tuple[np.ndarray, InspectionLabel]:
        cx  = random.randint(90, 165)
        cy  = random.randint(90, 165)
        r   = random.randint(10, 28)
        # Darker depression
        cv2.circle(img, (cx, cy), r, self.PART_COLOR - 40, -1)
        cv2.circle(img, (cx, cy), r, self.PART_COLOR - 60, 2)
        # Highlight rim
        cv2.ellipse(img, (cx-2, cy-2), (r//2, r//3), 45, 0, 180, self.PART_COLOR + 20, 1)
        severity = r / 28.0
        desc = f"Dent detected — radius {r}px, severity {severity:.0%}"
        return img, InspectionLabel(DefectType.DENT, False, desc, severity)

    def _apply_contamination(self, img) -> Tuple[np.ndarray, InspectionLabel]:
        n_blobs = random.randint(1, 4)
        severity = 0.0
        for _ in range(n_blobs):
            cx   = random.randint(70, 185)
            cy   = random.randint(70, 185)
            r    = random.randint(4, 18)
            # Dark oil/grease blob
            overlay = img.copy()
            cv2.circle(overlay, (cx, cy), r, random.randint(20, 60), -1)
            alpha = random.uniform(0.5, 0.9)
            cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
            severity = max(severity, r / 18.0)
        desc = f"{n_blobs} contamination spot(s) detected"
        return img, InspectionLabel(DefectType.CONTAMINATION, False, desc, severity)

    def _apply_dimension(self, img, part_type) -> Tuple[np.ndarray, InspectionLabel]:
        # Scale the entire part — too small or too large
        scale   = random.choice([random.uniform(0.70, 0.84), random.uniform(1.16, 1.30)])
        center  = (self.IMG_SIZE // 2, self.IMG_SIZE // 2)
        M       = cv2.getRotationMatrix2D(center, 0, scale)
        img     = cv2.warpAffine(img, M, (self.IMG_SIZE, self.IMG_SIZE),
                                 borderValue=self.BG_COLOR)
        direction = "undersized" if scale < 1.0 else "oversized"
        deviation = abs(scale - 1.0) * 100
        severity  = min(abs(scale - 1.0) / 0.30, 1.0)
        desc = f"Dimension error: part {direction} by {deviation:.1f}%"
        return img, InspectionLabel(DefectType.DIMENSION, False, desc, severity)

    def _apply_missing_hole(self, img, cx, cy, r) -> Tuple[np.ndarray, InspectionLabel]:
        # Intentionally fill over where a hole should be
        fill_color = self.PART_COLOR + random.randint(-10, 10)
        offsets    = [(0.55, 0.55), (-0.55, 0.55), (0.55, -0.55), (-0.55, -0.55)]
        n_missing  = random.randint(1, 2)
        chosen     = random.sample(offsets, n_missing)
        for dx, dy in chosen:
            hx = int(cx + r * dx * 0.7)
            hy = int(cy + r * dy * 0.7)
            cv2.circle(img, (hx, hy), 12, fill_color, -1)
        desc = f"{n_missing} reference hole(s) missing"
        return img, InspectionLabel(DefectType.MISSING_HOLE, False, desc, 0.8)

    def _add_noise(self, img) -> np.ndarray:
        noise = np.random.normal(0, 4, img.shape).astype(np.int16)
        img   = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Slight Gaussian blur (optics)
        img   = cv2.GaussianBlur(img, (3, 3), 0.5)
        return img
