"""Visualizador interactivo de la Rueda de Armonía Negativa (Círculo de Quintas + Eje Tónica/Quinta)."""

from __future__ import annotations

import math
from typing import List, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from inversemusic.core.harmony_engine import HarmonicAxisMap, build_negative_axis_map
from inversemusic.core.mir_analyzer import NOTE_NAMES_SHARP

# Orden del Círculo de Quintas (0=C, 7=G, 2=D, 9=A, 4=E, 11=B, 6=F#, 1=C#, 8=G#, 3=D#, 10=A#, 5=F)
CIRCLE_OF_FIFTHS = [0, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 5]


class HarmonicWheelWidget(QWidget):
    """Dibuja el Círculo de Quintas, el eje de Armonía Negativa y los 6 pares reflejados."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(230, 230)
        self._axis_map: HarmonicAxisMap = build_negative_axis_map(0)
        self._source_key_label = "C Major"
        self._target_key_label = "Eb Minor"

    def set_harmonic_data(self, axis_map: HarmonicAxisMap, source_key: str, target_key: str) -> None:
        self._axis_map = axis_map
        self._source_key_label = source_key
        self._target_key_label = target_key
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0 + 4.0
        radius = min(w, h) * 0.36

        # Fondo sutil
        p.fillRect(self.rect(), QColor("#141820"))

        # Título superior
        p.setPen(QColor("#9CA3AF"))
        p.setFont(QFont("Inter", 9, QFont.Weight.Bold))
        p.drawText(QRectF(8, 4, w - 16, 18), Qt.AlignmentFlag.AlignCenter, f"{self._source_key_label}  →  {self._target_key_label}")

        # Anillo base
        p.setPen(QPen(QColor("#2A3140"), 1.5))
        p.drawEllipse(QPointF(cx, cy), radius, radius)

        # Posiciones de los 12 pitch classes en el círculo de quintas
        pos_map: dict[int, QPointF] = {}
        tonic_idx = CIRCLE_OF_FIFTHS.index(self._axis_map.tonic_pc % 12)
        for i, pc in enumerate(CIRCLE_OF_FIFTHS):
            # Coloca la tónica arriba-izquierda (11:30) y la quinta arriba-derecha (12:30) para eje vertical perfecto!
            rel_idx = (i - tonic_idx) % 12
            angle_deg = -105.0 + rel_idx * 30.0
            rad = math.radians(angle_deg)
            pos_map[pc] = QPointF(cx + radius * math.cos(rad), cy + radius * math.sin(rad))

        # Eje vertical de reflexión Armonía Negativa (entre tónica y dominante)
        axis_pen = QPen(QColor("#F59E0B"), 2.0, Qt.PenStyle.DashLine)
        p.setPen(axis_pen)
        p.drawLine(QPointF(cx, cy - radius - 14), QPointF(cx, cy + radius + 14))

        # Conectar los 6 pares reflejados con líneas sutiles horizontales
        pair_pen = QPen(QColor("#14B8A6"), 1.2)
        pair_pen.setColor(QColor(20, 184, 166, 110))
        p.setPen(pair_pen)
        pairs: List[Tuple[int, int]] = self._axis_map.pairs
        for a, b in pairs:
            if a in pos_map and b in pos_map:
                p.drawLine(pos_map[a], pos_map[b])

        # Nodos de notas
        node_r = 14.0
        font_note = QFont("Inter", 8, QFont.Weight.Bold)
        p.setFont(font_note)
        for pc, pt in pos_map.items():
            is_tonic = pc == self._axis_map.tonic_pc % 12
            is_dom = pc == self._axis_map.dominant_pc % 12
            if is_tonic:
                fill = QColor("#D97706")
                border = QColor("#FCD34D")
                txt = QColor("#FFFFFF")
            elif is_dom:
                fill = QColor("#0F766E")
                border = QColor("#2DD4BF")
                txt = QColor("#FFFFFF")
            else:
                fill = QColor("#1D2330")
                border = QColor("#374151")
                txt = QColor("#D1D5DB")

            p.setBrush(fill)
            p.setPen(QPen(border, 1.4))
            p.drawEllipse(pt, node_r, node_r)

            p.setPen(txt)
            label = NOTE_NAMES_SHARP[pc]
            p.drawText(
                QRectF(pt.x() - node_r, pt.y() - node_r, node_r * 2, node_r * 2),
                Qt.AlignmentFlag.AlignCenter,
                label,
            )

        # Leyenda inferior
        p.setPen(QColor("#F59E0B"))
        p.setFont(QFont("Inter", 8))
        p.drawText(QRectF(8, h - 20, w - 16, 16), Qt.AlignmentFlag.AlignCenter, self._axis_map.axis_label)
        p.end()
