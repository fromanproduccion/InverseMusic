"""Diálogo de Gestor de Modelos ACE-Step 1.5 / 1.5 XL (MIT) y Perfil de Hardware."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QProcess, Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from inversemusic.core.acestep_backend import MODEL_CATALOG, get_models_root, is_model_installed
from inversemusic.core.device import DeviceProfile
from inversemusic.workers.protocol import parse_event


class ModelManagerDialog(QDialog):
    """Permite inspeccionar hardware, descargar checkpoints MIT de ACE-Step 1.5 y configurar servidor remoto."""

    def __init__(self, device: DeviceProfile, remote_url: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Gestor de Modelos IA — ACE-Step 1.5 (Licencia MIT)")
        self.resize(680, 520)
        self._device = device
        self._proc: QProcess | None = None
        self._payload_tmp: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        hw_card = QFrame()
        hw_card.setObjectName("StudioCard")
        hw_lay = QVBoxLayout(hw_card)
        hw_lay.setContentsMargins(14, 10, 14, 10)
        hw_title = QLabel("HARDWARE DETECTADO Y RECOMENDACIÓN")
        hw_title.setObjectName("SectionTitle")
        hw_info = QLabel(device.summary_line())
        hw_info.setStyleSheet("color: #2DD4BF; font-weight: 700; font-size: 13px;")
        hw_deps = QLabel(
            f"Carpeta de modelos: {get_models_root()}  |  "
            f"PyTorch: {'Sí' if device.torch_available else 'No'}  ·  "
            f"Diffusers: {'Sí' if device.diffusers_available else 'No'}  ·  "
            f"ACE-Step nativo: {'Sí' if device.acestep_available else 'No'}"
        )
        hw_deps.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        hw_deps.setWordWrap(True)
        hw_lay.addWidget(hw_title)
        hw_lay.addWidget(hw_info)
        hw_lay.addWidget(hw_deps)
        root.addWidget(hw_card)

        why = QLabel(
            "Por qué ACE-Step 1.5 XL / Turbo: es el modelo abierto más avanzado de 2026 con licencia MIT "
            "(uso comercial permitido). Otros modelos como YuE2 o HeartMuLa usan licencias CC BY-NC no comerciales."
        )
        why.setWordWrap(True)
        why.setStyleSheet("color: #FCD34D; font-size: 11px;")
        root.addWidget(why)

        self._status_labels: dict[str, QLabel] = {}
        self._dl_buttons: dict[str, QPushButton] = {}

        for spec in MODEL_CATALOG:
            card = QFrame()
            card.setObjectName("StudioCard")
            row = QHBoxLayout(card)
            row.setContentsMargins(14, 10, 14, 10)

            info_col = QVBoxLayout()
            info_col.setSpacing(3)
            name_lbl = QLabel(spec.name)
            name_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #F9FAFB;")
            meta_lbl = QLabel(
                f"{spec.license_name}  ·  VRAM mín: {spec.vram_min_gb:.0f} GB  ·  Disco: {spec.disk_size_gb:.1f} GB  ·  48 kHz Estéreo"
            )
            meta_lbl.setStyleSheet("color: #14B8A6; font-size: 11px;")
            desc_lbl = QLabel(spec.description)
            desc_lbl.setWordWrap(True)
            desc_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px;")
            info_col.addWidget(name_lbl)
            info_col.addWidget(meta_lbl)
            info_col.addWidget(desc_lbl)
            row.addLayout(info_col, 1)

            right_col = QVBoxLayout()
            right_col.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            installed = is_model_installed(spec.id)
            st_lbl = QLabel("INSTALADO" if installed else "NO DESCARGADO")
            st_lbl.setStyleSheet(
                f"font-size: 10px; font-weight: 700; color: {'#34D399' if installed else '#9CA3AF'};"
            )
            st_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            self._status_labels[spec.id] = st_lbl
            right_col.addWidget(st_lbl)

            if spec.id != "studio-hybrid-synth":
                btn = QPushButton("Re-verificar" if installed else "Descargar MIT")
                btn.clicked.connect(lambda _=False, mid=spec.id: self._start_download(mid))
                self._dl_buttons[spec.id] = btn
                right_col.addWidget(btn)
            row.addLayout(right_col)
            root.addWidget(card)

        # Servidor remoto / local ACE-Step 1.5 REST API (opcional)
        api_card = QFrame()
        api_card.setObjectName("StudioCard")
        api_lay = QVBoxLayout(api_card)
        api_lay.setContentsMargins(14, 10, 14, 10)
        api_t = QLabel("SERVIDOR LOCAL / REMOTO ACE-STEP 1.5 (OPCIONAL)")
        api_t.setObjectName("SectionTitle")
        self.remote_url_edit = QLineEdit(remote_url)
        self.remote_url_edit.setPlaceholderText("Ej: http://127.0.0.1:8001 (dejalo vacío para ejecución local automática)")
        api_lay.addWidget(api_t)
        api_lay.addWidget(self.remote_url_edit)
        root.addWidget(api_card)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.hide()
        self._progress_msg = QLabel("")
        self._progress_msg.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        root.addWidget(self._progress)
        root.addWidget(self._progress_msg)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close_btn = QPushButton("Guardar y Cerrar")
        close_btn.setObjectName("PrimaryButton")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def remote_api_url(self) -> str:
        return self.remote_url_edit.text().strip()

    def _start_download(self, model_id: str) -> None:
        if self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(self, "Descarga en curso", "Ya hay una descarga activa.")
            return
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump({"model_id": model_id}, tmp)
            self._payload_tmp = Path(tmp.name)

        self._progress.show()
        self._progress.setValue(5)
        self._progress_msg.setText(f"Iniciando descarga de {model_id}...")

        self._proc = QProcess(self)
        self._proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._on_stdout)
        self._proc.finished.connect(lambda code, _st: self._on_finished(model_id, code))
        self._proc.start(
            sys.executable,
            ["-m", "inversemusic.workers.process_worker", "--task", "download_model", "--payload-file", str(self._payload_tmp)],
        )

    def _on_stdout(self) -> None:
        if self._proc is None:
            return
        raw = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="ignore")
        for line in raw.splitlines():
            ev = parse_event(line)
            if not ev:
                continue
            if ev.get("type") == "progress":
                self._progress.setValue(int(round(float(ev.get("value", 0)) * 100)))
                self._progress_msg.setText(str(ev.get("message", "")))
            elif ev.get("type") == "error":
                QMessageBox.warning(self, "Error al descargar", str(ev.get("message", "Error desconocido")))

    def _on_finished(self, model_id: str, exit_code: int) -> None:
        if self._payload_tmp:
            self._payload_tmp.unlink(missing_ok=True)
            self._payload_tmp = None
        if exit_code == 0 and is_model_installed(model_id):
            self._progress.setValue(100)
            self._status_labels[model_id].setText("INSTALADO")
            self._status_labels[model_id].setStyleSheet("font-size: 10px; font-weight: 700; color: #34D399;")
            self._dl_buttons[model_id].setText("Re-verificar")
            self._progress_msg.setText(f"Modelo {model_id} instalado correctamente.")
        else:
            self._progress_msg.setText("No se pudo completar la descarga. Verificá pip install -e '.[ai]'.")
