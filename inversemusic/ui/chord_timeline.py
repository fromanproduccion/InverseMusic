"""Tira comparativa compás por compás: Acordes Originales vs Acordes Inversos (Armonía Negativa)."""

from __future__ import annotations

from typing import List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from inversemusic.core.mir_analyzer import ChordEvent


class ChordTimelineWidget(QWidget):
    """Muestra la transformación armónica compás por compás con cifrado americano y números romanos."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(112)
        self.setMaximumHeight(124)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        self._container = QWidget()
        self._container.setStyleSheet("background: transparent;")
        self._hbox = QHBoxLayout(self._container)
        self._hbox.setContentsMargins(4, 4, 4, 4)
        self._hbox.setSpacing(6)
        self._scroll.setWidget(self._container)
        root.addWidget(self._scroll)

        self._show_placeholder()

    def _clear(self) -> None:
        while self._hbox.count():
            item = self._hbox.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _show_placeholder(self) -> None:
        self._clear()
        lbl = QLabel("Cargá una canción para ver la progresión de acordes original y su inversión armónica compás por compás.")
        lbl.setStyleSheet("color: #6B7280; padding: 14px;")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hbox.addWidget(lbl)

    def set_chords(self, original: List[ChordEvent], inverted: List[ChordEvent]) -> None:
        self._clear()
        if not original or not inverted:
            self._show_placeholder()
            return

        for oc, ic in zip(original, inverted):
            card = QFrame()
            card.setFixedWidth(92)
            card.setStyleSheet(
                "QFrame { background-color: #161B24; border: 1px solid #283042; border-radius: 7px; }"
            )
            lay = QVBoxLayout(card)
            lay.setContentsMargins(6, 5, 6, 5)
            lay.setSpacing(2)

            bar_lbl = QLabel(f"C.{oc.bar_index + 1}")
            bar_lbl.setStyleSheet("color: #6B7280; font-size: 10px; font-weight: 700; border: none;")
            bar_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

            orig_lbl = QLabel(f"{oc.symbol}  ({oc.roman_numeral})")
            orig_lbl.setStyleSheet("color: #F59E0B; font-size: 11px; font-weight: 700; border: none;")
            orig_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

            arrow = QLabel("↓")
            arrow.setStyleSheet("color: #4B5563; font-size: 10px; border: none;")
            arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)

            inv_lbl = QLabel(f"{ic.symbol}  ({ic.roman_numeral})")
            inv_lbl.setStyleSheet("color: #2DD4BF; font-size: 12px; font-weight: 700; border: none;")
            inv_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

            lay.addWidget(bar_lbl)
            lay.addWidget(orig_lbl)
            lay.addWidget(arrow)
            lay.addWidget(inv_lbl)
            self._hbox.addWidget(card)

        self._hbox.addStretch(1)
