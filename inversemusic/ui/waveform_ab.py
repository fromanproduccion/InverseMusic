"""Visor dual sincronizado de formas de onda A (Original) vs B (Inverse Master) con secciones y playhead."""

from __future__ import annotations

from typing import List

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import QWidget

from inversemusic.core.mir_analyzer import SectionEvent


class WaveformABWidget(QWidget):
    """Muestra la onda original (arriba, ámbar) y la obra generada (abajo, turquesa) con seek interactivo."""

    seekRequested = Signal(float)  # posición normalizada [0.0, 1.0]

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(168)
        self._peaks_a: np.ndarray = np.zeros(0, dtype=np.float32)
        self._peaks_b: np.ndarray = np.zeros(0, dtype=np.float32)
        self._sections: List[SectionEvent] = []
        self._duration_a: float = 0.0
        self._duration_b: float = 0.0
        self._playhead: float = 0.0  # 0..1
        self._active_channel: str = "B"

    def set_original_peaks(self, peaks: np.ndarray, duration_sec: float, sections: List[SectionEvent] | None = None) -> None:
        self._peaks_a = peaks
        self._duration_a = duration_sec
        if sections is not None:
            self._sections = sections
        self.update()

    def set_generated_peaks(self, peaks: np.ndarray, duration_sec: float) -> None:
        self._peaks_b = peaks
        self._duration_b = duration_sec
        self.update()

    def set_playhead(self, norm_pos: float) -> None:
        self._playhead = float(np.clip(norm_pos, 0.0, 1.0))
        self.update()

    def set_active_channel(self, channel: str) -> None:
        self._active_channel = channel
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.width() > 0:
            norm = float(np.clip(event.position().x() / float(self.width()), 0.0, 1.0))
            self._playhead = norm
            self.seekRequested.emit(norm)
            self.update()

    def _draw_lane(
        self,
        p: QPainter,
        rect: QRectF,
        peaks: np.ndarray,
        label: str,
        bar_color: QColor,
        is_active: bool,
    ) -> None:
        bg = QColor("#171C26") if is_active else QColor("#12151C")
        p.fillRect(rect, bg)
        p.setPen(QPen(QColor("#273040"), 1.0))
        p.drawRect(rect)

        mid_y = rect.center().y()
        p.setPen(QPen(QColor("#232A37"), 1.0))
        p.drawLine(int(rect.left()), int(mid_y), int(rect.right()), int(mid_y))

        if len(peaks) > 0:
            n = len(peaks)
            w = rect.width()
            max_amp = rect.height() * 0.40
            p.setPen(QPen(bar_color, 1.4))
            step = max(1, int(n / max(1, int(w))))
            for x_px in range(int(w)):
                idx = min(n - 1, int((x_px / max(1.0, w)) * n))
                amp = float(peaks[idx]) * max_amp
                x = rect.left() + x_px
                p.drawLine(int(x), int(mid_y - amp), int(x), int(mid_y + amp))
        else:
            p.setPen(QColor("#6B7280"))
            p.setFont(QFont("Inter", 10))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Sin audio cargado todavía")

        # Etiqueta de pista
        p.setFont(QFont("Inter", 9, QFont.Weight.Bold))
        p.setPen(bar_color if is_active else QColor("#9CA3AF"))
        p.drawText(QRectF(rect.left() + 8, rect.top() + 4, 260, 18), Qt.AlignmentFlag.AlignLeft, label)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = float(self.width()), float(self.height())
        p.fillRect(self.rect(), QColor("#0F1115"))

        top_bar_h = 20.0
        lane_h = (h - top_bar_h - 6.0) / 2.0

        # Marcadores de secciones arriba
        if self._sections and self._duration_a > 0:
            p.setFont(QFont("Inter", 8, QFont.Weight.Bold))
            for idx, sec in enumerate(self._sections):
                x0 = (sec.start_sec / self._duration_a) * w
                x1 = (sec.end_sec / self._duration_a) * w
                sec_rect = QRectF(x0, 0, max(24.0, x1 - x0), top_bar_h - 2)
                c = QColor("#1F2937") if idx % 2 == 0 else QColor("#252F3F")
                p.fillRect(sec_rect, c)
                p.setPen(QColor("#D1D5DB"))
                p.drawText(sec_rect.adjusted(4, 0, -2, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, sec.label)

        rect_a = QRectF(0, top_bar_h, w, lane_h)
        rect_b = QRectF(0, top_bar_h + lane_h + 6.0, w, lane_h)

        dur_a_txt = f"{self._duration_a:.1f}s" if self._duration_a > 0 else "—"
        dur_b_txt = f"{self._duration_b:.1f}s" if self._duration_b > 0 else "—"

        self._draw_lane(
            p,
            rect_a,
            self._peaks_a,
            f"A · ORIGINAL ({dur_a_txt})",
            QColor("#F59E0B"),
            self._active_channel == "A",
        )
        self._draw_lane(
            p,
            rect_b,
            self._peaks_b,
            f"B · INVERSEMUSIC MASTER ({dur_b_txt})",
            QColor("#14B8A6"),
            self._active_channel in ("B", "G"),
        )

        # Playhead sincronizado
        px = self._playhead * w
        p.setPen(QPen(QColor("#F9FAFB"), 1.6))
        p.drawLine(int(px), int(top_bar_h), int(px), int(h))
        p.end()
