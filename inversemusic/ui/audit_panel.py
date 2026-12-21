"""Panel de Auditoría Anti-Copyright (5 Ejes) y Reporte de Mastering."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget

from inversemusic.core.copyright_auditor import OriginalityAudit
from inversemusic.core.mastering import MasteringReport


class AuditPanelWidget(QFrame):
    """Muestra el puntaje compuesto de originalidad, los 5 ejes de distancia y métricas LUFS/dBTP."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StudioCard")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("AUDITORÍA ANTI-COPYRIGHT (5 EJES)")
        title.setObjectName("SectionTitle")
        header.addWidget(title)
        header.addStretch(1)

        self._badge = QLabel("PENDIENTE")
        self._badge.setStyleSheet(
            "background-color: #1F2532; color: #9CA3AF; padding: 3px 10px; border-radius: 5px; font-weight: 700; font-size: 11px;"
        )
        header.addWidget(self._badge)
        layout.addLayout(header)

        # Puntaje grande
        score_row = QHBoxLayout()
        self._score_lbl = QLabel("— %")
        self._score_lbl.setStyleSheet("font-size: 28px; font-weight: 800; color: #F9FAFB;")
        score_row.addWidget(self._score_lbl)

        self._master_lbl = QLabel("Mastering: — LUFS · — dBTP")
        self._master_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        self._master_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        score_row.addWidget(self._master_lbl, 1)
        layout.addLayout(score_row)

        # Barras por eje
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        self._bars: dict[str, tuple[QProgressBar, QLabel]] = {}
        axes = [
            ("harmonic", "Distancia Armónica (Croma)"),
            ("melodic", "Contorno Melódico (Invariante)"),
            ("spectral", "Huella Espectral (MFCC / Content ID)"),
            ("rhythmic", "Patrón Rítmico (Onsets)"),
            ("tonal", "Divergencia Tonal y Estructural"),
        ]
        for row, (key, text) in enumerate(axes):
            lbl = QLabel(text)
            lbl.setStyleSheet("color: #D1D5DB; font-size: 11px;")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            val = QLabel("—")
            val.setStyleSheet("color: #9CA3AF; font-size: 11px; font-weight: 700;")
            val.setFixedWidth(42)
            val.setAlignment(Qt.AlignmentFlag.AlignRight)

            grid.addWidget(lbl, row, 0)
            grid.addWidget(bar, row, 1)
            grid.addWidget(val, row, 2)
            self._bars[key] = (bar, val)

        layout.addLayout(grid)

        self._notes = QLabel(
            "0% reutilización de audio fuente. Generá una versión inversa para calcular la auditoría."
        )
        self._notes.setWordWrap(True)
        self._notes.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        layout.addWidget(self._notes)

    def update_audit(self, audit: OriginalityAudit, mastering: MasteringReport | None = None) -> None:
        self._score_lbl.setText(f"{audit.overall_originality_pct:.1f}%")

        if audit.risk_level == "LOW":
            bg, fg = "#064E3B", "#34D399"
        elif audit.risk_level == "MODERATE":
            bg, fg = "#78350F", "#FBBF24"
        else:
            bg, fg = "#7F1D1D", "#F87171"

        self._badge.setText(audit.risk_label_es)
        self._badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; padding: 3px 10px; border-radius: 5px; font-weight: 700; font-size: 11px;"
        )
        self._score_lbl.setStyleSheet(f"font-size: 28px; font-weight: 800; color: {fg};")

        values = {
            "harmonic": audit.harmonic_distance_pct,
            "melodic": audit.melodic_contour_distance_pct,
            "spectral": audit.spectral_fingerprint_distance_pct,
            "rhythmic": audit.rhythmic_distance_pct,
            "tonal": audit.tonal_structural_divergence_pct,
        }
        for key, pct in values.items():
            bar, lbl = self._bars[key]
            bar.setValue(int(round(pct)))
            lbl.setText(f"{pct:.0f}%")
            color = "#14B8A6" if pct >= 70 else ("#F59E0B" if pct >= 50 else "#EF4444")
            bar.setStyleSheet(
                f"QProgressBar {{ background-color: #101319; border: 1px solid #262C38; border-radius: 4px; }}"
                f"QProgressBar::chunk {{ background-color: {color}; border-radius: 3px; }}"
            )

        if mastering is not None:
            self._master_lbl.setText(
                f"Mastering: {mastering.integrated_lufs:.1f} LUFS · True Peak {mastering.true_peak_dbtp:.2f} dBTP · Dinámica {mastering.crest_factor_db:.1f} dB"
            )

        rec = audit.recommendations[0] if audit.recommendations else ""
        self._notes.setText(f"Motor: {audit.engine_used} | {audit.model_license}. {rec}")
