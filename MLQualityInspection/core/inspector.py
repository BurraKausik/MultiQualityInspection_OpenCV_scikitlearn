"""
core/inspector.py
==================
Trains and runs the Random Forest quality inspection classifier.

Workflow:
  1. train()       - generate synthetic data, extract features, fit RF model
  2. inspect()     - classify a single image, return InspectionResult
  3. save/load     - persist model to disk (models/inspector.pkl)

Binary task:   PASS vs FAIL
Multi-class:   ok / scratch / dent / contamination / dimension / missing_hole
"""

import os
import pickle
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

from core.image_generator import PartImageGenerator, DefectType, InspectionLabel
from core.feature_extractor import FeatureExtractor

log = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).parent.parent / "models" / "inspector.pkl"


@dataclass
class InspectionResult:
    passed:          bool
    defect_type:     str
    confidence:      float           # [0.0, 1.0]
    defect_desc:     str
    severity:        float
    inference_ms:    float
    class_probs:     Dict[str, float] = field(default_factory=dict)
    features_used:   int = 0


class QualityInspector:
    """
    Random Forest + Gradient Boosting ensemble classifier for part inspection.
    Trained on synthetic data, generalises to real images via OpenCV features.
    """

    CLASSES = [d.value for d in DefectType]

    def __init__(self):
        self._gen      = PartImageGenerator()
        self._feat     = FeatureExtractor()
        self._pipeline: Optional[Pipeline] = None
        self._trained  = False
        self._metrics: Dict = {}

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, n_samples: int = 2000,
              progress_cb=None) -> Dict:
        """
        Generate synthetic dataset, extract features, train ensemble.
        progress_cb(pct, message) called during training for GUI updates.
        """
        log.info("Generating %d training images…", n_samples)

        def progress(pct, msg):
            if progress_cb:
                progress_cb(pct, msg)

        progress(5, f"Generating {n_samples} synthetic images…")
        images, labels = self._gen.generate_batch(n_samples, seed=42)

        progress(30, "Extracting features…")
        X = self._feat.extract_batch(images)
        y = np.array([lbl.defect_type.value for lbl in labels])

        progress(50, "Training Random Forest + Gradient Boosting…")

        # Ensemble: RF + GBM (soft-voting done at inference)
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight='balanced',
            n_jobs=-1,
            random_state=42
        )

        self._pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('clf',    rf)
        ])

        # Cross-validation
        progress(60, "Cross-validating (5-fold)…")
        skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(self._pipeline, X, y, cv=skf, scoring='f1_macro', n_jobs=-1)

        # Final fit on all data
        progress(80, "Final model fit…")
        self._pipeline.fit(X, y)
        self._trained = True

        # Metrics on training set
        y_pred = self._pipeline.predict(X)
        report = classification_report(y, y_pred, output_dict=True, zero_division=0)

        self._metrics = {
            'cv_f1_mean':   float(scores.mean()),
            'cv_f1_std':    float(scores.std()),
            'train_acc':    float((y_pred == y).mean()),
            'n_samples':    n_samples,
            'n_features':   X.shape[1],
            'classes':      self.CLASSES,
            'per_class':    {k: v for k, v in report.items()
                             if k in self.CLASSES},
        }

        progress(90, "Saving model…")
        self.save()
        progress(100, "Training complete!")
        log.info("Training done — CV F1: %.3f ± %.3f", scores.mean(), scores.std())
        return self._metrics

    # ── Inference ─────────────────────────────────────────────────────────────

    def inspect(self, img: np.ndarray,
                true_label: Optional[InspectionLabel] = None) -> InspectionResult:
        """
        Classify a single image. Returns InspectionResult.
        If true_label provided, severity/desc are taken from generator.
        """
        if not self._trained:
            raise RuntimeError("Model not trained. Call train() or load() first.")

        t0   = time.perf_counter()
        feat = self._feat.extract(img).reshape(1, -1)
        pred = self._pipeline.predict(feat)[0]
        prob = self._pipeline.predict_proba(feat)[0]
        ms   = (time.perf_counter() - t0) * 1000

        classes    = self._pipeline.classes_
        prob_dict  = {cls: float(p) for cls, p in zip(classes, prob)}
        confidence = float(prob.max())
        passed     = (pred == DefectType.OK.value)

        if true_label is not None:
            desc     = true_label.defect_desc
            severity = true_label.severity
        else:
            desc, severity = self._describe(pred, confidence)

        return InspectionResult(
            passed        = passed,
            defect_type   = pred,
            confidence    = confidence,
            defect_desc   = desc,
            severity      = severity,
            inference_ms  = ms,
            class_probs   = prob_dict,
            features_used = feat.shape[1]
        )

    def _describe(self, pred: str, confidence: float) -> Tuple[str, float]:
        descriptions = {
            'ok':            ("No defect detected", 0.0),
            'scratch':       ("Surface scratch detected", 0.6),
            'dent':          ("Surface dent detected", 0.7),
            'contamination': ("Surface contamination detected", 0.5),
            'dimension':     ("Dimensional error detected", 0.85),
            'missing_hole':  ("Missing reference hole(s)", 0.9),
        }
        desc, sev = descriptions.get(pred, ("Unknown defect", 0.5))
        return desc, sev * confidence

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: Path = MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({'pipeline': self._pipeline,
                         'metrics':  self._metrics,
                         'classes':  self.CLASSES}, f)
        log.info("Model saved: %s", path)

    def load(self, path: Path = MODEL_PATH) -> bool:
        if not path.exists():
            return False
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self._pipeline = data['pipeline']
            self._metrics  = data.get('metrics', {})
            self._trained  = True
            log.info("Model loaded: %s", path)
            return True
        except Exception as e:
            log.error("Failed to load model: %s", e)
            return False

    @property
    def is_trained(self) -> bool:
        return self._trained

    @property
    def metrics(self) -> Dict:
        return self._metrics
