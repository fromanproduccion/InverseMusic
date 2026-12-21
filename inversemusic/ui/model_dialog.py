"""Diálogo de Gestor de Modelos ACE-Step 1.5 / 1.5 XL (MIT), importación de carpeta y Python IA."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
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

from inversemusic.core.acestep_backend import (
    MODEL_CATALOG,
    find_installed_model_dir,
    get_app_models_dir,
    get_models_root,
    is_model_installed,
)
from inversemusic.core.device import DeviceProfile
from inversemusic.core.runtime_python import build_worker_command, find_ai_python
from inversemusic.workers.protocol import parse_event


class ModelManagerDialog(QDialog):
    """Permite descargar, importar desde carpeta descargada, abrir carpeta de modelos y configurar Python IA / API."""

    def __init__(
        self,
        device: DeviceProfile,
        remote_url: str = "",
        ai_python_path: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Gestor de Modelos IA — ACE-Step 1.5 (Licencia MIT)")
        self.resize(740, 620)
        self._device = device
        self._proc: QProcess | None = None
        self._payload_tmp: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)

        # Hardware & Folders card
        hw_card = QFrame()
        hw_card.setObjectName("StudioCard")
        hw_lay = QVBoxLayout(hw_card)
        hw_lay.setContentsMargins(14, 10, 14, 10)
        hw_lay.setSpacing(5)
        hw_title = QLabel("HARDWARE DETECTADO Y CARPETAS DE MODELOS")
        hw_title.setObjectName("SectionTitle")
        hw_info = QLabel(device.summary_line())
        hw_info.setStyleSheet("color: #2DD4BF; font-weight: 700; font-size: 13px;")

        app_models = get_app_models_dir()
        user_models = Path.home() / ".inversemusic" / "models"
        hw_deps = QLabel(
            f"Carpeta junto al programa: {app_models}\n"
            f"Carpeta del usuario: {user_models}\n"
            f"PyTorch: {'Sí' if device.torch_available else 'No'}  ·  "
            f"Diffusers: {'Sí' if device.diffusers_available else 'No'}  ·  "
            f"ACE-Step nativo: {'Sí' if device.acestep_available else 'No'}"
        )
        hw_deps.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        hw_deps.setWordWrap(True)

        folder_row = QHBoxLayout()
        btn_open_folder = QPushButton("Abrir carpeta de modelos")
        btn_open_folder.clicked.connect(self._open_models_folder)
        folder_row.addWidget(btn_open_folder)
        folder_row.addStretch(1)

        hw_lay.addWidget(hw_title)
        hw_lay.addWidget(hw_info)
        hw_lay.addWidget(hw_deps)
        hw_lay.addLayout(folder_row)
        root.addWidget(hw_card)

        why = QLabel(
            "Podés descargar los pesos desde Hugging Face (clic en el enlace o 'Descargar MIT') e importarlos directo a la carpeta del programa."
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
                f"{spec.license_name}  ·  VRAM mín: {spec.vram_min_gb:.0f} GB  ·  Disco: {spec.disk_size_gb:.1f} GB"
            )
            meta_lbl.setStyleSheet("color: #14B8A6; font-size: 11px;")
            desc_lbl = QLabel(spec.description)
            desc_lbl.setWordWrap(True)
            desc_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px;")
            info_col.addWidget(name_lbl)
            info_col.addWidget(meta_lbl)
            info_col.addWidget(desc_lbl)

            if spec.id != "studio-hybrid-synth":
                hf_url = f"https://huggingface.co/{spec.hf_repo}"
                link_lbl = QLabel(f'<a href="{hf_url}" style="color:#60A5FA;">Enlace Hugging Face: {spec.hf_repo}</a>')
                link_lbl.setOpenExternalLinks(True)
                link_lbl.setStyleSheet("font-size: 11px;")
                info_col.addWidget(link_lbl)

            row.addLayout(info_col, 1)

            right_col = QVBoxLayout()
            right_col.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            right_col.setSpacing(5)
            found_dir = find_installed_model_dir(spec.id)
            installed = found_dir is not None
            st_lbl = QLabel("INSTALADO" if installed else "NO DESCARGADO")
            st_lbl.setStyleSheet(
                f"font-size: 10px; font-weight: 700; color: {'#34D399' if installed else '#9CA3AF'};"
            )
            st_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            if installed and spec.id != "studio-hybrid-synth" and found_dir is not None:
                st_lbl.setToolTip(str(found_dir))
            self._status_labels[spec.id] = st_lbl
            right_col.addWidget(st_lbl)

            if spec.id != "studio-hybrid-synth":
                btn_import = QPushButton("Importar carpeta...")
                btn_import.clicked.connect(lambda _=False, mid=spec.id: self._import_model_folder(mid))
                right_col.addWidget(btn_import)

                btn = QPushButton("Re-verificar" if installed else "Descargar MIT")
                btn.clicked.connect(lambda _=False, mid=spec.id: self._start_download(mid))
                self._dl_buttons[spec.id] = btn
                right_col.addWidget(btn)
            row.addLayout(right_col)
            root.addWidget(card)

        # Python externo con PyTorch/CUDA (para ejecutable .exe / .app)
        py_card = QFrame()
        py_card.setObjectName("StudioCard")
        py_lay = QVBoxLayout(py_card)
        py_lay.setContentsMargins(14, 10, 14, 10)
        py_lay.setSpacing(5)
        py_t = QLabel("PYTHON EXTERNO CON PYTORCH / CUDA (PARA INSTALADOR .EXE / .APP)")
        py_t.setObjectName("SectionTitle")
        py_row = QHBoxLayout()
        self.ai_python_edit = QLineEdit(ai_python_path)
        self.ai_python_edit.setPlaceholderText("Opcional: ruta a python.exe / python3 con torch + diffusers instalados")
        btn_detect_py = QPushButton("Auto-detectar")
        btn_detect_py.clicked.connect(self._auto_detect_python)
        btn_browse_py = QPushButton("Examinar...")
        btn_browse_py.clicked.connect(self._browse_python)
        py_row.addWidget(self.ai_python_edit, 1)
        py_row.addWidget(btn_detect_py)
        py_row.addWidget(btn_browse_py)
        py_lay.addWidget(py_t)
        py_lay.addLayout(py_row)
        root.addWidget(py_card)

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

    def ai_python_path(self) -> str:
        return self.ai_python_edit.text().strip()

    def _open_models_folder(self) -> None:
        folder = get_models_root()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _auto_detect_python(self) -> None:
        found = find_ai_python(self.ai_python_edit.text().strip())
        if found:
            self.ai_python_edit.setText(found)
            self._progress_msg.setText(f"Python con PyTorch/Diffusers detectado: {found}")
        else:
            QMessageBox.information(
                self,
                "Python con IA no encontrado",
                "No se detectó un Python con `torch` y `diffusers` instalados en el sistema.\n"
                "Podés seguir usando el motor integrado Studio Hybrid Synth o instalar `pip install torch diffusers transformers`.",
            )

    def _browse_python(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "Seleccionar intérprete Python", str(Path.home()))
        if file_path:
            self.ai_python_edit.setText(file_path)

    def _import_model_folder(self, model_id: str) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Seleccionar carpeta del modelo descargado (debe contener .safetensors o model_index.json)",
            str(Path.home()),
        )
        if not folder:
            return
        self._launch_worker("import_model", {"model_id": model_id, "source_folder": folder}, model_id)

    def _start_download(self, model_id: str) -> None:
        self._launch_worker("download_model", {"model_id": model_id}, model_id)

    def _launch_worker(self, task: str, payload: dict, model_id: str) -> None:
        if self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(self, "Operación en curso", "Ya hay una tarea de modelo activa.")
            return
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(payload, tmp)
            self._payload_tmp = Path(tmp.name)

        self._progress.show()
        self._progress.setValue(5)
        self._progress_msg.setText(f"Procesando {model_id}...")

        prog, args, env_extra = build_worker_command(
            task,
            self._payload_tmp,
            prefer_ai_python=(task == "download_model"),
            preferred_python=self.ai_python_path(),
        )
        self._proc = QProcess(self)
        if env_extra:
            qenv = QProcessEnvironment.systemEnvironment()
            for k, v in env_extra.items():
                qenv.insert(k, v)
            self._proc.setProcessEnvironment(qenv)
        self._proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._on_stdout)
        self._proc.finished.connect(lambda code, _st: self._on_finished(model_id, code))
        self._proc.start(prog, args)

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
                QMessageBox.warning(self, "Error en modelo", str(ev.get("message", "Error desconocido")))

    def _on_finished(self, model_id: str, exit_code: int) -> None:
        if self._payload_tmp:
            self._payload_tmp.unlink(missing_ok=True)
            self._payload_tmp = None
        if exit_code == 0 and is_model_installed(model_id):
            self._progress.setValue(100)
            self._status_labels[model_id].setText("INSTALADO")
            self._status_labels[model_id].setStyleSheet("font-size: 10px; font-weight: 700; color: #34D399;")
            self._dl_buttons[model_id].setText("Re-verificar")
            self._progress_msg.setText(f"Modelo {model_id} listo en {find_installed_model_dir(model_id)}.")
        else:
            self._progress_msg.setText("No se pudo completar la operación del modelo.")
