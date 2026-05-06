"""
dashboard.py
=============
ML Quality Inspection Dashboard
Author: Kausik Burra | Automation & SPS Consultant

Tabs:
  Live Inspection  — real-time part image + classification result
  Statistics       — pass/fail rates, defect distribution
  Model Info       — training metrics, feature count, CV scores
  Settings         — inspection speed, confidence threshold
"""

import sys
import queue
import threading
import time
import collections
import tkinter as tk
from pathlib import Path
from datetime import datetime
from typing import Deque

import cv2
import numpy as np
import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).parent))
from core.image_generator import PartImageGenerator, DefectType
from core.inspector        import QualityInspector, InspectionResult
from core.database         import InspectionDatabase

# ── Theme ──────────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

DARK    = "#1a1a2e"
PANEL   = "#16213e"
CARD    = "#0f3460"
ACCENT  = "#00d4ff"
GREEN   = "#00ff88"
RED     = "#ff4757"
ORANGE  = "#ffa502"
YELLOW  = "#ffd32a"
TEXT    = "#e0e0e0"
MUTED   = "#8899aa"

DEFECT_COLORS = {
    'ok':            GREEN,
    'scratch':       ORANGE,
    'dent':          YELLOW,
    'contamination': "#ff6b81",
    'dimension':     RED,
    'missing_hole':  "#a29bfe",
}

IMG_DISPLAY = 280   # display size for part image


class Dashboard(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("ML Quality Inspection Dashboard")
        self.geometry("1280x820")
        self.configure(fg_color=DARK)
        self.minsize(1024, 700)

        self._gen        = PartImageGenerator()
        self._inspector  = QualityInspector()
        self._db         = InspectionDatabase()
        self._running    = False
        self._interval   = tk.DoubleVar(value=1.5)
        self._threshold  = tk.DoubleVar(value=0.60)
        self._result_q   = queue.Queue(maxsize=50)
        self._history: Deque = collections.deque(maxlen=100)
        self._total = self._passed = self._failed = 0
        self._current_img = None
        self._photo       = None

        self._build_ui()
        self._auto_train()

    # ══════════════════════════════════════════════════════════════════════════
    # UI Construction
    # ══════════════════════════════════════════════════════════════════════════

    def _build_ui(self):
        # Header
        hdr = ctk.CTkFrame(self, fg_color=PANEL, height=56, corner_radius=0)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        ctk.CTkLabel(hdr, text="🔍  ML Quality Inspection Dashboard",
                     font=("Segoe UI", 17, "bold"), text_color=ACCENT).pack(side="left", padx=20)
        self._status_lbl = ctk.CTkLabel(hdr, text="⏳ Loading model…",
                                         font=("Segoe UI", 12), text_color=MUTED)
        self._status_lbl.pack(side="right", padx=20)

        # Tabs
        tabs = ctk.CTkTabview(self, fg_color=DARK,
                               segmented_button_fg_color=PANEL,
                               segmented_button_selected_color=ACCENT,
                               segmented_button_selected_hover_color="#009fc0",
                               text_color=TEXT)
        tabs.pack(fill="both", expand=True, padx=10, pady=(6, 10))
        for t in ["Live Inspection", "Statistics", "Model Info", "Settings"]:
            tabs.add(t)

        self._build_live(tabs.tab("Live Inspection"))
        self._build_stats(tabs.tab("Statistics"))
        self._build_model(tabs.tab("Model Info"))
        self._build_settings(tabs.tab("Settings"))

    # ── Live Inspection Tab ───────────────────────────────────────────────────

    def _build_live(self, parent):
        parent.configure(fg_color=DARK)

        # Left — image viewer
        left = ctk.CTkFrame(parent, fg_color=PANEL, corner_radius=12, width=320)
        left.pack(side="left", fill="y", padx=(0, 8), pady=8)
        left.pack_propagate(False)

        ctk.CTkLabel(left, text="Part Image", font=("Segoe UI", 12, "bold"),
                     text_color=MUTED).pack(pady=(12, 4))

        self._img_canvas = tk.Canvas(left, width=IMG_DISPLAY, height=IMG_DISPLAY,
                                      bg="#0f0f1a", highlightthickness=2,
                                      highlightbackground=CARD)
        self._img_canvas.pack(padx=16, pady=8)

        self._verdict_lbl = ctk.CTkLabel(left, text="—",
                                          font=("Segoe UI", 28, "bold"),
                                          text_color=MUTED)
        self._verdict_lbl.pack(pady=4)

        self._defect_lbl = ctk.CTkLabel(left, text="Waiting for inspection…",
                                         font=("Segoe UI", 12),
                                         text_color=MUTED, wraplength=280)
        self._defect_lbl.pack(pady=4)

        # Confidence bar
        ctk.CTkLabel(left, text="Confidence", font=("Segoe UI", 10),
                     text_color=MUTED).pack()
        self._conf_bar = ctk.CTkProgressBar(left, width=260,
                                             progress_color=ACCENT)
        self._conf_bar.set(0)
        self._conf_bar.pack(pady=(2, 4))
        self._conf_val = ctk.CTkLabel(left, text="—", font=("Segoe UI", 11),
                                       text_color=MUTED)
        self._conf_val.pack()

        ctk.CTkLabel(left, text="Inference Time", font=("Segoe UI", 10),
                     text_color=MUTED).pack(pady=(8, 0))
        self._ms_lbl = ctk.CTkLabel(left, text="—", font=("Segoe UI", 11),
                                     text_color=MUTED)
        self._ms_lbl.pack()

        # Control buttons
        btn_frame = ctk.CTkFrame(left, fg_color="transparent")
        btn_frame.pack(pady=12)
        self._start_btn = ctk.CTkButton(btn_frame, text="▶  Start",
                                         command=self._toggle_inspection,
                                         fg_color=GREEN, text_color="#000",
                                         font=("Segoe UI", 13, "bold"), width=120)
        self._start_btn.pack(side="left", padx=4)
        ctk.CTkButton(btn_frame, text="⟳  Single",
                      command=self._inspect_once,
                      fg_color=CARD, font=("Segoe UI", 13), width=100).pack(side="left", padx=4)

        # Right — KPIs + probability bars
        right = ctk.CTkFrame(parent, fg_color=DARK)
        right.pack(side="left", fill="both", expand=True, pady=8)

        # KPI row
        kpi_row = ctk.CTkFrame(right, fg_color="transparent")
        kpi_row.pack(fill="x", pady=(0, 8))

        self._kpi_total  = self._kpi(kpi_row, "Inspected", "0")
        self._kpi_passed = self._kpi(kpi_row, "Passed", "0", GREEN)
        self._kpi_failed = self._kpi(kpi_row, "Failed", "0", RED)
        self._kpi_rate   = self._kpi(kpi_row, "Pass Rate", "—%", ACCENT)
        for w in [self._kpi_total, self._kpi_passed, self._kpi_failed, self._kpi_rate]:
            w.pack(side="left", padx=4, expand=True, fill="x")

        # Class probability bars
        prob_frame = ctk.CTkFrame(right, fg_color=PANEL, corner_radius=12)
        prob_frame.pack(fill="x", pady=(0, 8), padx=0)
        ctk.CTkLabel(prob_frame, text="Class Probabilities",
                     font=("Segoe UI", 12, "bold"), text_color=MUTED).pack(anchor="w", padx=14, pady=(10, 4))

        self._prob_bars = {}
        self._prob_vals = {}
        classes_display = [
            ("ok", "✅  OK — No Defect"),
            ("scratch", "🔴  Scratch"),
            ("dent", "🟡  Dent"),
            ("contamination", "🟠  Contamination"),
            ("dimension", "🔴  Dimension Error"),
            ("missing_hole", "🟣  Missing Hole"),
        ]
        for key, label in classes_display:
            row = ctk.CTkFrame(prob_frame, fg_color="transparent")
            row.pack(fill="x", padx=14, pady=2)
            ctk.CTkLabel(row, text=label, width=200, anchor="w",
                         font=("Segoe UI", 11), text_color=TEXT).pack(side="left")
            bar = ctk.CTkProgressBar(row, width=280,
                                      progress_color=DEFECT_COLORS.get(key, ACCENT))
            bar.set(0)
            bar.pack(side="left", padx=8)
            val = ctk.CTkLabel(row, text="0%", width=50, anchor="e",
                                font=("Segoe UI", 11), text_color=MUTED)
            val.pack(side="left")
            self._prob_bars[key] = bar
            self._prob_vals[key] = val

        # Recent history chart
        chart_frame = ctk.CTkFrame(right, fg_color=PANEL, corner_radius=12)
        chart_frame.pack(fill="both", expand=True, pady=(0, 0))
        ctk.CTkLabel(chart_frame, text="Recent Inspection Results",
                     font=("Segoe UI", 11), text_color=MUTED).pack(anchor="w", padx=12, pady=(8, 0))

        fig = Figure(figsize=(7, 2.2), facecolor=PANEL)
        self._hist_ax = fig.add_subplot(111)
        self._hist_ax.set_facecolor(DARK)
        for sp in self._hist_ax.spines.values():
            sp.set_color("#334455")
        self._hist_ax.tick_params(colors=MUTED, labelsize=7)
        fig.tight_layout(pad=1.2)
        self._hist_canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        self._hist_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

    # ── Statistics Tab ────────────────────────────────────────────────────────

    def _build_stats(self, parent):
        parent.configure(fg_color=DARK)

        fig = Figure(figsize=(10, 5), facecolor=DARK)
        self._stat_ax1 = fig.add_subplot(121)
        self._stat_ax2 = fig.add_subplot(122)
        for ax in [self._stat_ax1, self._stat_ax2]:
            ax.set_facecolor(PANEL)
            for sp in ax.spines.values():
                sp.set_color("#334455")
            ax.tick_params(colors=MUTED, labelsize=8)
        fig.tight_layout(pad=2.0)

        self._stat_canvas = FigureCanvasTkAgg(fig, master=parent)
        self._stat_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        ctk.CTkButton(parent, text="🔄  Refresh",
                      command=self._refresh_stats,
                      fg_color=ACCENT, text_color="#000",
                      font=("Segoe UI", 12, "bold"), width=140).pack(pady=4)

    # ── Model Info Tab ────────────────────────────────────────────────────────

    def _build_model(self, parent):
        parent.configure(fg_color=DARK)
        self._model_text = ctk.CTkTextbox(parent, fg_color=PANEL,
                                           text_color=TEXT,
                                           font=("Courier New", 12))
        self._model_text.pack(fill="both", expand=True, padx=8, pady=8)
        self._model_text.insert("end", "Training model… please wait.")
        self._model_text.configure(state="disabled")

        ctk.CTkButton(parent, text="🔄  Retrain Model",
                      command=lambda: threading.Thread(
                          target=self._train_model, daemon=True).start(),
                      fg_color=CARD, font=("Segoe UI", 12), width=160).pack(pady=4)

    # ── Settings Tab ─────────────────────────────────────────────────────────

    def _build_settings(self, parent):
        parent.configure(fg_color=DARK)
        frame = ctk.CTkFrame(parent, fg_color=PANEL, corner_radius=12)
        frame.pack(padx=20, pady=20, fill="x")

        ctk.CTkLabel(frame, text="Inspection Speed",
                     font=("Segoe UI", 13, "bold"), text_color=TEXT).pack(anchor="w", padx=16, pady=(16,4))
        ctk.CTkLabel(frame, text="Interval between inspections (seconds)",
                     font=("Segoe UI", 11), text_color=MUTED).pack(anchor="w", padx=16)
        ctk.CTkSlider(frame, from_=0.3, to=3.0, variable=self._interval,
                      number_of_steps=27, width=400).pack(padx=16, pady=4)
        self._interval_lbl = ctk.CTkLabel(frame, text="1.5s",
                                           font=("Segoe UI", 11), text_color=ACCENT)
        self._interval_lbl.pack(anchor="w", padx=16, pady=(0,12))
        self._interval.trace_add("write", lambda *_: self._interval_lbl.configure(
            text=f"{self._interval.get():.1f}s"))

        ctk.CTkLabel(frame, text="Confidence Threshold",
                     font=("Segoe UI", 13, "bold"), text_color=TEXT).pack(anchor="w", padx=16, pady=(12,4))
        ctk.CTkLabel(frame, text="Minimum confidence to accept classification",
                     font=("Segoe UI", 11), text_color=MUTED).pack(anchor="w", padx=16)
        ctk.CTkSlider(frame, from_=0.3, to=0.95, variable=self._threshold,
                      number_of_steps=26, width=400).pack(padx=16, pady=4)
        self._thresh_lbl = ctk.CTkLabel(frame, text="60%",
                                         font=("Segoe UI", 11), text_color=ACCENT)
        self._thresh_lbl.pack(anchor="w", padx=16, pady=(0,12))
        self._threshold.trace_add("write", lambda *_: self._thresh_lbl.configure(
            text=f"{self._threshold.get()*100:.0f}%"))

        ctk.CTkButton(frame, text="🗑  Clear Database",
                      command=self._clear_db,
                      fg_color=CARD, hover_color=RED,
                      font=("Segoe UI", 12), width=160).pack(padx=16, pady=16, anchor="w")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _kpi(self, parent, title, value, color=ACCENT):
        f = ctk.CTkFrame(parent, fg_color=CARD, corner_radius=12)
        ctk.CTkLabel(f, text=title, font=("Segoe UI", 10), text_color=MUTED).pack(pady=(8,0))
        lbl = ctk.CTkLabel(f, text=value, font=("Segoe UI", 26, "bold"), text_color=color)
        lbl.pack(pady=(0,8))
        return lbl

    # ══════════════════════════════════════════════════════════════════════════
    # Model Training
    # ══════════════════════════════════════════════════════════════════════════

    def _auto_train(self):
        loaded = self._inspector.load()
        if loaded:
            self._set_status("✅ Model loaded", GREEN)
            self._update_model_info()
        else:
            threading.Thread(target=self._train_model, daemon=True).start()

    def _train_model(self):
        self._set_status("⏳ Training model…", YELLOW)

        def progress(pct, msg):
            self.after(0, lambda: self._set_status(f"⏳ {msg} ({pct}%)", YELLOW))

        try:
            self._inspector.train(n_samples=1500, progress_cb=progress)
            self.after(0, self._set_status, "✅ Model ready", GREEN)
            self.after(0, self._update_model_info)
        except Exception as e:
            self.after(0, self._set_status, f"❌ Training failed: {e}", RED)

    def _update_model_info(self):
        m = self._inspector.metrics
        if not m:
            return
        lines = [
            "=" * 55,
            "  ML Quality Inspector — Model Report",
            "=" * 55,
            f"  Algorithm:       Random Forest (sklearn)",
            f"  Training samples:{m.get('n_samples', 0):>8}",
            f"  Feature vector:  {m.get('n_features', 0):>8} dimensions",
            f"",
            f"  Cross-Validation (5-fold F1 macro):",
            f"    Mean:  {m.get('cv_f1_mean', 0):.4f}",
            f"    Std:   ± {m.get('cv_f1_std', 0):.4f}",
            f"    Train acc: {m.get('train_acc', 0):.4f}",
            f"",
            "  Per-class Precision / Recall / F1:",
            "-" * 55,
        ]
        for cls in self._inspector.CLASSES:
            pc = m.get('per_class', {}).get(cls, {})
            p  = pc.get('precision', 0)
            r  = pc.get('recall',    0)
            f  = pc.get('f1-score',  0)
            lines.append(f"  {cls:<18} P:{p:.2f}  R:{r:.2f}  F1:{f:.2f}")
        lines += [
            "-" * 55,
            "",
            "  Feature extraction pipeline:",
            "    - Intensity statistics  (11 features)",
            "    - Edge / gradient       ( 8 features)",
            "    - Contour / geometry    (15 features)",
            "    - LBP texture histogram (26 features)",
            "    - HOG descriptor        (36 features)",
            "    - Hough circle detect   ( 4 features)",
            "=" * 55,
        ]
        self._model_text.configure(state="normal")
        self._model_text.delete("1.0", "end")
        self._model_text.insert("end", "\n".join(lines))
        self._model_text.configure(state="disabled")

    # ══════════════════════════════════════════════════════════════════════════
    # Inspection Logic
    # ══════════════════════════════════════════════════════════════════════════

    def _toggle_inspection(self):
        if self._running:
            self._running = False
            self._start_btn.configure(text="▶  Start", fg_color=GREEN)
        else:
            if not self._inspector.is_trained:
                self._set_status("⚠️  Model not ready yet", ORANGE)
                return
            self._running = True
            self._start_btn.configure(text="⏹  Stop", fg_color=RED)
            threading.Thread(target=self._inspection_loop, daemon=True).start()
        self._poll_results()

    def _inspect_once(self):
        if not self._inspector.is_trained:
            self._set_status("⚠️  Model not ready yet", ORANGE)
            return
        threading.Thread(target=self._run_single, daemon=True).start()
        self._poll_results()

    def _inspection_loop(self):
        while self._running:
            self._run_single()
            time.sleep(self._interval.get())

    def _run_single(self):
        img, true_label = self._gen.generate()
        result = self._inspector.inspect(img, true_label)
        self._db.log(result)
        # Convert to RGB for display
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        # Draw verdict border
        color = (0, 255, 136) if result.passed else (255, 71, 87)
        cv2.rectangle(img_rgb, (2, 2), (253, 253), color, 4)
        # Label on image
        label_text = "PASS" if result.passed else f"FAIL: {result.defect_type}"
        cv2.putText(img_rgb, label_text, (8, 248),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        self._result_q.put((img_rgb, result))

    def _poll_results(self):
        try:
            while True:
                img_rgb, result = self._result_q.get_nowait()
                self._update_display(img_rgb, result)
        except queue.Empty:
            pass
        if self._running:
            self.after(200, self._poll_results)

    def _update_display(self, img_rgb: np.ndarray, result: InspectionResult):
        # Image
        pil = Image.fromarray(img_rgb).resize((IMG_DISPLAY, IMG_DISPLAY), Image.NEAREST)
        self._photo = ImageTk.PhotoImage(pil)
        self._img_canvas.create_image(0, 0, anchor="nw", image=self._photo)

        # Verdict
        color = GREEN if result.passed else RED
        self._verdict_lbl.configure(
            text="✅  PASS" if result.passed else "❌  FAIL",
            text_color=color)
        self._defect_lbl.configure(text=result.defect_desc)

        # Confidence
        self._conf_bar.set(result.confidence)
        self._conf_bar.configure(progress_color=
            GREEN if result.confidence > 0.8 else (ORANGE if result.confidence > 0.6 else RED))
        self._conf_val.configure(text=f"{result.confidence*100:.1f}%")
        self._ms_lbl.configure(text=f"{result.inference_ms:.1f} ms")

        # Probability bars
        for key, bar in self._prob_bars.items():
            p = result.class_probs.get(key, 0.0)
            bar.set(p)
            self._prob_vals[key].configure(text=f"{p*100:.0f}%")

        # KPIs
        self._total  += 1
        if result.passed:
            self._passed += 1
        else:
            self._failed += 1
        rate = self._passed / max(self._total, 1)
        self._kpi_total.configure(text=str(self._total))
        self._kpi_passed.configure(text=str(self._passed))
        self._kpi_failed.configure(text=str(self._failed))
        self._kpi_rate.configure(
            text=f"{rate*100:.1f}%",
            text_color=GREEN if rate > 0.85 else (ORANGE if rate > 0.70 else RED))

        # History chart
        self._history.append(1 if result.passed else 0)
        self._draw_history()

        # Auto refresh stats
        self._refresh_stats()

    def _draw_history(self):
        ax = self._hist_ax
        ax.clear()
        ax.set_facecolor(DARK)
        for sp in ax.spines.values():
            sp.set_color("#334455")
        ax.tick_params(colors=MUTED, labelsize=7)
        data = list(self._history)
        x    = list(range(len(data)))
        colors = [GREEN if v else RED for v in data]
        ax.bar(x, data, color=colors, width=0.8, alpha=0.85)
        ax.set_ylim([0, 1.3])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["FAIL", "PASS"], color=MUTED, fontsize=7)
        ax.set_xlabel("last 100 inspections", color=MUTED, fontsize=7)
        if len(data) >= 5:
            window = min(10, len(data))
            rolling = np.convolve(data, np.ones(window)/window, mode='valid')
            ax.plot(range(window-1, len(data)), rolling,
                    color=ACCENT, linewidth=1.5, label="rolling avg")
        self._hist_canvas.draw_idle()

    def _refresh_stats(self):
        stats = self._db.get_stats()
        ax1, ax2 = self._stat_ax1, self._stat_ax2

        # Pie chart — pass/fail
        ax1.clear()
        ax1.set_facecolor(PANEL)
        passed = stats.get('passed', 0)
        failed = stats.get('failed', 0)
        if passed + failed > 0:
            ax1.pie([passed, failed],
                    labels=[f"PASS\n{passed}", f"FAIL\n{failed}"],
                    colors=[GREEN, RED],
                    autopct='%1.1f%%',
                    textprops={'color': TEXT, 'fontsize': 9},
                    startangle=90)
        ax1.set_title("Pass / Fail Distribution",
                      color=TEXT, fontsize=10, pad=10)

        # Bar chart — defect types
        ax2.clear()
        ax2.set_facecolor(PANEL)
        dc = stats.get('defect_counts', {})
        if dc:
            keys   = list(dc.keys())
            vals   = list(dc.values())
            colors = [DEFECT_COLORS.get(k, ACCENT) for k in keys]
            bars   = ax2.bar(keys, vals, color=colors, alpha=0.85, width=0.6)
            ax2.set_title("Defect Type Breakdown",
                          color=TEXT, fontsize=10, pad=10)
            ax2.set_xlabel("Defect Type", color=MUTED, fontsize=8)
            ax2.set_ylabel("Count", color=MUTED, fontsize=8)
            ax2.tick_params(colors=MUTED, labelsize=7)
            for sp in ax2.spines.values():
                sp.set_color("#334455")
            for bar, val in zip(bars, vals):
                ax2.text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + 0.3, str(val),
                         ha='center', va='bottom',
                         color=TEXT, fontsize=8)
        self._stat_canvas.draw_idle()

    def _clear_db(self):
        self._db.clear()
        self._total = self._passed = self._failed = 0
        self._kpi_total.configure(text="0")
        self._kpi_passed.configure(text="0")
        self._kpi_failed.configure(text="0")
        self._kpi_rate.configure(text="—%")

    def _set_status(self, text, color=MUTED):
        self._status_lbl.configure(text=text, text_color=color)

    def on_close(self):
        self._running = False
        self.destroy()


if __name__ == "__main__":
    app = Dashboard()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
