"""Ventana principal de estudio de InverseMusic (macOS & Windows)."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from inversemusic import __version__
from inversemusic.core.acestep_backend import MODEL_CATALOG, GenerationRequest
from inversemusic.core.audio_io import SUPPORTED_EXTENSIONS, TARGET_SR, compute_waveform_peaks, load_audio, save_audio
from inversemusic.core.copyright_auditor import OriginalityAudit
from inversemusic.core.device import DeviceProfile, detect_device_profile
from inversemusic.core.harmony_engine import (
    STRATEGY_METADATA,
    TransformConfig,
    TransformedBlueprint,
    transform_musical_dna,
)
from inversemusic.core.mastering import MasteringReport
from inversemusic.core.mir_analyzer import ChordEvent, MelodyNote, MusicalDNA, SectionEvent, analyze_audio
from inversemusic.core.runtime_python import build_worker_command
from inversemusic.ui.audio_player import AudioABPlayer
from inversemusic.ui.audit_panel import AuditPanelWidget
from inversemusic.ui.chord_timeline import ChordTimelineWidget
from inversemusic.ui.harmonic_wheel import HarmonicWheelWidget
from inversemusic.ui.model_dialog import ModelManagerDialog
from inversemusic.ui.waveform_ab import WaveformABWidget
from inversemusic.workers.protocol import parse_event


class MainWindow(QMainWindow):
    """Estudio completo de generación musical con Armonías Inversas y auditoría anti-copyright."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"InverseMusic v{__version__} — Studio Harmonic Inversion & ACE-Step 1.5 XL")
        self.resize(1340, 860)
        self.setMinimumSize(1080, 720)
        self.setAcceptDrops(True)

        self._device: DeviceProfile = detect_device_profile()
        self._remote_api_url: str = ""
        self._ai_python_path: str = ""
        self._source_path: Optional[Path] = None
        self._dna: Optional[MusicalDNA] = None
        self._blueprint: Optional[TransformedBlueprint] = None
        self._last_summary: Optional[dict] = None
        self._work_dir = Path(tempfile.mkdtemp(prefix="inversemusic_session_"))

        self._proc: Optional[QProcess] = None
        self._payload_tmp: Optional[Path] = None
        self._worker_raw_log: list[str] = []
        self._player = AudioABPlayer(self)

        self._build_ui()
        self._wire_signals()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # ── Header Bar ──────────────────────────────────────────────────────
        header = QFrame()
        header.setObjectName("HeaderBar")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(18, 12, 18, 12)
        h_lay.setSpacing(14)

        brand_col = QVBoxLayout()
        brand_col.setSpacing(1)
        title = QLabel("INVERSEMUSIC STUDIO")
        title.setObjectName("AppTitle")
        subtitle = QLabel("Armonías Inversas (Negative Harmony) · ACE-Step 1.5 XL (MIT) · Auditoría Anti-Copyright")
        subtitle.setObjectName("AppSubtitle")
        brand_col.addWidget(title)
        brand_col.addWidget(subtitle)
        h_lay.addLayout(brand_col)
        h_lay.addStretch(1)

        self._hw_pill = QLabel(self._device.summary_line())
        self._hw_pill.setStyleSheet(
            "background-color: #1A212E; color: #2DD4BF; border: 1px solid #2A3446; "
            "border-radius: 6px; padding: 5px 10px; font-size: 11px; font-weight: 600;"
        )
        h_lay.addWidget(self._hw_pill)

        self._btn_models = QPushButton("Modelos IA (MIT)")
        self._btn_load = QPushButton("Cargar Canción...")
        self._btn_load.setObjectName("AmberButton")
        h_lay.addWidget(self._btn_models)
        h_lay.addWidget(self._btn_load)
        main_lay.addWidget(header)

        # ── Body Splitter (Left Controls | Right Studio Visualizers) ────────
        body = QSplitter(Qt.Orientation.Horizontal)
        body.setContentsMargins(14, 12, 14, 10)
        body.setHandleWidth(8)

        # Left Panel: Controls
        left_panel = QWidget()
        left_panel.setMinimumWidth(382)
        left_panel.setMaximumWidth(440)
        left_lay = QVBoxLayout(left_panel)
        left_lay.setContentsMargins(0, 0, 4, 0)
        left_lay.setSpacing(10)

        # Card 1: Source Track DNA
        dna_card = QFrame()
        dna_card.setObjectName("StudioCard")
        dna_lay = QVBoxLayout(dna_card)
        dna_lay.setContentsMargins(14, 12, 14, 12)
        dna_lay.setSpacing(6)
        dna_t = QLabel("1. CANCIÓN DE REFERENCIA (ADN MUSICAL)")
        dna_t.setObjectName("SectionTitle")
        self._file_lbl = QLabel("Arrastrá un archivo WAV/MP3/FLAC/M4A aquí o hacé clic en 'Cargar Canción'")
        self._file_lbl.setWordWrap(True)
        self._file_lbl.setStyleSheet("color: #9CA3AF; font-size: 12px;")

        meta_grid = QGridLayout()
        self._lbl_key = QLabel("—")
        self._lbl_bpm = QLabel("—")
        self._lbl_dur = QLabel("—")
        self._lbl_mood = QLabel("—")
        for lbl in (self._lbl_key, self._lbl_bpm, self._lbl_dur):
            lbl.setObjectName("MetricValue")
        self._lbl_mood.setStyleSheet("color: #D1D5DB; font-size: 11px;")
        self._lbl_mood.setWordWrap(True)

        meta_grid.addWidget(self._metric_box("TONALIDAD", self._lbl_key), 0, 0)
        meta_grid.addWidget(self._metric_box("TEMPO", self._lbl_bpm), 0, 1)
        meta_grid.addWidget(self._metric_box("DURACIÓN", self._lbl_dur), 0, 2)

        dna_lay.addWidget(dna_t)
        dna_lay.addWidget(self._file_lbl)
        dna_lay.addLayout(meta_grid)
        dna_lay.addWidget(self._lbl_mood)
        left_lay.addWidget(dna_card)

        # Card 2: Harmonic Inversion & Anti-Copyright Controls
        ctrl_card = QFrame()
        ctrl_card.setObjectName("StudioCard")
        ctrl_lay = QVBoxLayout(ctrl_card)
        ctrl_lay.setContentsMargins(14, 12, 14, 12)
        ctrl_lay.setSpacing(8)
        ctrl_t = QLabel("2. MOTOR DE ARMONÍAS INVERSAS")
        ctrl_t.setObjectName("SectionTitle")
        ctrl_lay.addWidget(ctrl_t)

        form = QGridLayout()
        form.setVerticalSpacing(7)
        form.setHorizontalSpacing(8)

        form.addWidget(QLabel("Estrategia:"), 0, 0)
        self._cmb_strategy = QComboBox()
        for key, meta in STRATEGY_METADATA.items():
            self._cmb_strategy.addItem(meta["name"], key)
        self._cmb_strategy.setCurrentIndex(1)  # Anti-Copyright Pro por defecto
        form.addWidget(self._cmb_strategy, 0, 1)

        form.addWidget(QLabel("Re-orquestación:"), 1, 0)
        self._cmb_style = QComboBox()
        styles = [
            ("Auto (Complementaria Inteligente)", "auto"),
            ("Analog Synthwave & Neon Pop", "synthwave"),
            ("Modern Neo-Soul & Rhodes", "neo_soul"),
            ("Cinematic Electronic Pop", "cinematic_pop"),
            ("Melodic Deep House", "deep_house"),
            ("Indie Organic Studio Band", "acoustic_indie"),
        ]
        for label, val in styles:
            self._cmb_style.addItem(label, val)
        form.addWidget(self._cmb_style, 1, 1)

        form.addWidget(QLabel("Transposición (st):"), 2, 0)
        self._spn_transpose = QSpinBox()
        self._spn_transpose.setRange(-6, 6)
        self._spn_transpose.setValue(3)
        self._spn_transpose.setSuffix(" st")
        form.addWidget(self._spn_transpose, 2, 1)

        form.addWidget(QLabel("Shift BPM (%):"), 3, 0)
        self._spn_bpm_shift = QDoubleSpinBox()
        self._spn_bpm_shift.setRange(-15.0, 15.0)
        self._spn_bpm_shift.setSingleStep(0.5)
        self._spn_bpm_shift.setValue(5.5)
        self._spn_bpm_shift.setSuffix(" %")
        form.addWidget(self._spn_bpm_shift, 3, 1)

        form.addWidget(QLabel("Motor de Audio:"), 4, 0)
        self._cmb_model = QComboBox()
        self._cmb_model.addItem("Automático (Mejor disponible)", "auto")
        for spec in MODEL_CATALOG:
            self._cmb_model.addItem(spec.name, spec.id)
        form.addWidget(self._cmb_model, 4, 1)

        form.addWidget(QLabel("Modo ACE-Step:"), 5, 0)
        self._cmb_cond = QComboBox()
        self._cmb_cond.addItem("Guía Invertida (Máx. control armónico)", "inverted_guide")
        self._cmb_cond.addItem("Blueprint Puro (0% condicionamiento audio)", "pure_blueprint")
        form.addWidget(self._cmb_cond, 5, 1)

        form.addWidget(QLabel("Mastering LUFS:"), 6, 0)
        self._spn_lufs = QDoubleSpinBox()
        self._spn_lufs.setRange(-20.0, -9.0)
        self._spn_lufs.setSingleStep(0.5)
        self._spn_lufs.setValue(-14.0)
        self._spn_lufs.setSuffix(" LUFS")
        form.addWidget(self._spn_lufs, 6, 1)

        form.addWidget(QLabel("Semilla (Seed):"), 7, 0)
        self._spn_seed = QSpinBox()
        self._spn_seed.setRange(1, 999999)
        self._spn_seed.setValue(42)
        form.addWidget(self._spn_seed, 7, 1)

        ctrl_lay.addLayout(form)

        self._chk_invert_mel = QCheckBox("Invertir contorno melódico (espejo interválico)")
        self._chk_invert_mel.setChecked(True)
        self._chk_auto_escalate = QCheckBox("Auto-escalar si Originalidad < 72%")
        self._chk_auto_escalate.setChecked(True)
        self._chk_stems = QCheckBox("Exportar Stems separados (Chords, Bass, Lead, Drums)")
        self._chk_stems.setChecked(False)
        ctrl_lay.addWidget(self._chk_invert_mel)
        ctrl_lay.addWidget(self._chk_auto_escalate)
        ctrl_lay.addWidget(self._chk_stems)

        btn_row = QHBoxLayout()
        self._btn_generate = QPushButton("Generar Obra Inversa")
        self._btn_generate.setObjectName("PrimaryButton")
        self._btn_generate.setEnabled(False)
        self._btn_cancel = QPushButton("Cancelar")
        self._btn_cancel.setObjectName("DangerButton")
        self._btn_cancel.setEnabled(False)
        btn_row.addWidget(self._btn_generate, 1)
        btn_row.addWidget(self._btn_cancel)
        ctrl_lay.addLayout(btn_row)

        left_lay.addWidget(ctrl_card)

        # Card 3: Export Actions
        exp_card = QFrame()
        exp_card.setObjectName("StudioCard")
        exp_lay = QVBoxLayout(exp_card)
        exp_lay.setContentsMargins(14, 10, 14, 10)
        exp_lay.setSpacing(6)
        exp_t = QLabel("3. EXPORTACIÓN PROFESIONAL")
        exp_t.setObjectName("SectionTitle")
        exp_lay.addWidget(exp_t)

        exp_grid = QGridLayout()
        self._btn_exp_wav = QPushButton("Guardar Master WAV / FLAC")
        self._btn_exp_midi = QPushButton("Exportar MIDI (.mid)")
        self._btn_exp_cert = QPushButton("Certificado Auditoría")
        for b in (self._btn_exp_wav, self._btn_exp_midi, self._btn_exp_cert):
            b.setEnabled(False)
        exp_grid.addWidget(self._btn_exp_wav, 0, 0, 1, 2)
        exp_grid.addWidget(self._btn_exp_midi, 1, 0)
        exp_grid.addWidget(self._btn_exp_cert, 1, 1)
        exp_lay.addLayout(exp_grid)
        left_lay.addWidget(exp_card)
        left_lay.addStretch(1)

        body.addWidget(left_panel)

        # Right Panel: Studio Visualizers, A/B Transport, Harmonic Wheel, Audit
        right_panel = QWidget()
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(4, 0, 0, 0)
        right_lay.setSpacing(10)

        # Waveform + Transport Card
        wave_card = QFrame()
        wave_card.setObjectName("StudioCard")
        wave_lay = QVBoxLayout(wave_card)
        wave_lay.setContentsMargins(12, 10, 12, 10)
        wave_lay.setSpacing(8)

        self._waveform = WaveformABWidget()
        wave_lay.addWidget(self._waveform)

        transport = QHBoxLayout()
        self._btn_play = QPushButton("▶ Reproducir")
        self._btn_stop = QPushButton("■ Detener")
        self._btn_ch_a = QPushButton("A · Original")
        self._btn_ch_b = QPushButton("B · Inverse Master")
        self._btn_ch_g = QPushButton("G · Guía MIDI Synth")
        for b in (self._btn_ch_a, self._btn_ch_b, self._btn_ch_g):
            b.setObjectName("ToggleAB")
            b.setCheckable(True)
        self._btn_ch_b.setChecked(True)

        vol_lbl = QLabel("Vol:")
        vol_lbl.setStyleSheet("color: #9CA3AF; font-size: 11px;")
        self._sld_vol = QSlider(Qt.Orientation.Horizontal)
        self._sld_vol.setRange(0, 100)
        self._sld_vol.setValue(85)
        self._sld_vol.setFixedWidth(95)

        transport.addWidget(self._btn_play)
        transport.addWidget(self._btn_stop)
        transport.addSpacing(10)
        transport.addWidget(self._btn_ch_a)
        transport.addWidget(self._btn_ch_b)
        transport.addWidget(self._btn_ch_g)
        transport.addStretch(1)
        transport.addWidget(vol_lbl)
        transport.addWidget(self._sld_vol)
        wave_lay.addLayout(transport)
        right_lay.addWidget(wave_card)

        # Chord Comparison Timeline
        ch_card = QFrame()
        ch_card.setObjectName("StudioCard")
        ch_lay = QVBoxLayout(ch_card)
        ch_lay.setContentsMargins(12, 8, 12, 8)
        ch_lay.setSpacing(4)
        ch_t = QLabel("PROGRESIÓN ARMÓNICA: ORIGINAL (ÁMBAR)  →  INVERSA (TURQUESA)")
        ch_t.setObjectName("SectionTitle")
        self._chord_timeline = ChordTimelineWidget()
        ch_lay.addWidget(ch_t)
        ch_lay.addWidget(self._chord_timeline)
        right_lay.addWidget(ch_card)

        # Lower Tabs: Audit & Harmonic Wheel | ACE-Step 1.5 Prompt & Notes
        tabs = QTabWidget()

        tab_overview = QWidget()
        ov_lay = QHBoxLayout(tab_overview)
        ov_lay.setContentsMargins(10, 10, 10, 10)
        ov_lay.setSpacing(10)
        self._wheel = HarmonicWheelWidget()
        self._wheel.setFixedWidth(255)
        self._audit_panel = AuditPanelWidget()
        ov_lay.addWidget(self._wheel)
        ov_lay.addWidget(self._audit_panel, 1)
        tabs.addTab(tab_overview, "Rueda Armónica · Auditoría Anti-Copyright")

        tab_prompt = QWidget()
        pr_lay = QVBoxLayout(tab_prompt)
        pr_lay.setContentsMargins(12, 10, 12, 10)
        pr_lay.setSpacing(6)
        pr_lbl = QLabel("PROMPT ESTRUCTURADO PARA ACE-STEP 1.5 XL (EDITABLE):")
        pr_lbl.setObjectName("SectionTitle")
        self._prompt_edit = QPlainTextEdit()
        self._prompt_edit.setPlaceholderText("Se genera automáticamente al cargar la canción...")
        self._prompt_edit.setMaximumHeight(105)
        notes_lbl = QLabel("NOTAS DE TRANSFORMACIÓN Y REGISTRO:")
        notes_lbl.setObjectName("SectionTitle")
        self._log_box = QPlainTextEdit()
        self._log_box.setReadOnly(True)
        pr_lay.addWidget(pr_lbl)
        pr_lay.addWidget(self._prompt_edit)
        pr_lay.addWidget(notes_lbl)
        pr_lay.addWidget(self._log_box, 1)
        tabs.addTab(tab_prompt, "Blueprint ACE-Step 1.5 · Registro")

        right_lay.addWidget(tabs, 1)
        body.addWidget(right_panel)
        body.setStretchFactor(0, 0)
        body.setStretchFactor(1, 1)
        main_lay.addWidget(body, 1)

        # ── Footer Progress Bar ─────────────────────────────────────────────
        footer = QFrame()
        footer.setObjectName("HeaderBar")
        f_lay = QHBoxLayout(footer)
        f_lay.setContentsMargins(16, 7, 16, 7)
        self._status_lbl = QLabel("Listo · Cargá una canción para comenzar.")
        self._status_lbl.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFixedWidth(240)
        f_lay.addWidget(self._status_lbl, 1)
        f_lay.addWidget(self._progress)
        main_lay.addWidget(footer)

    def _metric_box(self, label: str, value_lbl: QLabel) -> QWidget:
        box = QFrame()
        box.setStyleSheet("background-color: #101319; border: 1px solid #222836; border-radius: 6px;")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(1)
        t = QLabel(label)
        t.setObjectName("MetricLabel")
        t.setStyleSheet("border: none; color: #9CA3AF; font-size: 10px;")
        value_lbl.setStyleSheet("border: none; color: #F9FAFB; font-size: 14px; font-weight: 700;")
        lay.addWidget(t)
        lay.addWidget(value_lbl)
        return box

    def _wire_signals(self) -> None:
        self._btn_load.clicked.connect(self._open_file_dialog)
        self._btn_models.clicked.connect(self._open_model_manager)
        self._btn_generate.clicked.connect(self._start_generation)
        self._btn_cancel.clicked.connect(self._cancel_worker)

        self._btn_exp_wav.clicked.connect(self._export_master_audio)
        self._btn_exp_midi.clicked.connect(self._export_midi)
        self._btn_exp_cert.clicked.connect(self._export_certificate)

        # Vista previa instantánea de armonía al cambiar controles
        self._cmb_strategy.currentIndexChanged.connect(self._refresh_harmonic_preview)
        self._cmb_style.currentIndexChanged.connect(self._refresh_harmonic_preview)
        self._spn_transpose.valueChanged.connect(self._refresh_harmonic_preview)
        self._spn_bpm_shift.valueChanged.connect(self._refresh_harmonic_preview)
        self._chk_invert_mel.stateChanged.connect(self._refresh_harmonic_preview)

        # Transporte A/B
        self._btn_play.clicked.connect(self._player.play_pause)
        self._btn_stop.clicked.connect(self._player.stop)
        self._btn_ch_a.clicked.connect(lambda: self._switch_channel("A"))
        self._btn_ch_b.clicked.connect(lambda: self._switch_channel("B"))
        self._btn_ch_g.clicked.connect(lambda: self._switch_channel("G"))
        self._sld_vol.valueChanged.connect(self._player.set_volume)
        self._waveform.seekRequested.connect(self._player.seek_normalized)
        self._player.positionChanged.connect(self._waveform.set_playhead)
        self._player.playbackStateChanged.connect(
            lambda playing: self._btn_play.setText("❚❚ Pausar" if playing else "▶ Reproducir")
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            path = Path(urls[0].toLocalFile())
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                self.load_source_song(path)

    def _current_transform_config(self) -> TransformConfig:
        return TransformConfig(
            strategy=str(self._cmb_strategy.currentData()),
            transpose_semitones=int(self._spn_transpose.value()),
            bpm_shift_percent=float(self._spn_bpm_shift.value()),
            invert_melody=bool(self._chk_invert_mel.isChecked()),
            reorchestrate_style=str(self._cmb_style.currentData()),
            seed=int(self._spn_seed.value()),
        )

    def _open_file_dialog(self) -> None:
        exts = " ".join(f"*{e}" for e in SUPPORTED_EXTENSIONS)
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar canción de referencia",
            str(Path.home()),
            f"Archivos de Audio ({exts});;Todos los archivos (*.*)",
        )
        if file_path:
            self.load_source_song(Path(file_path))

    def load_source_song(self, path: Path) -> None:
        self._source_path = path
        self._file_lbl.setText(f"Archivo: {path.name}")
        self._status_lbl.setText(f"Analizando ADN musical de {path.name}...")
        self._progress.setValue(25)
        try:
            buf = load_audio(path, target_sr=TARGET_SR)
            self._dna = analyze_audio(buf)
            peaks = compute_waveform_peaks(buf.samples, num_bins=1200)
            self._waveform.set_original_peaks(peaks, buf.duration, self._dna.sections)
            self._player.set_track("A", path)

            self._lbl_key.setText(self._dna.key_name)
            self._lbl_bpm.setText(f"{self._dna.bpm:.1f}")
            self._lbl_dur.setText(f"{self._dna.duration_sec:.1f} s")
            self._lbl_mood.setText(
                f"Perfil: {', '.join(self._dna.style_tags)} · Brillo {self._dna.brightness_hz:.0f} Hz"
            )
            self._btn_generate.setEnabled(True)
            self._refresh_harmonic_preview()
            self._progress.setValue(100)
            self._status_lbl.setText(f"Análisis listo: {self._dna.key_name} @ {self._dna.bpm:.1f} BPM.")
        except Exception as exc:  # noqa: BLE001
            self._progress.setValue(0)
            QMessageBox.critical(self, "Error al cargar audio", str(exc))

    def _refresh_harmonic_preview(self) -> None:
        if self._dna is None:
            return
        cfg = self._current_transform_config()
        self._blueprint = transform_musical_dna(self._dna, cfg)
        self._wheel.set_harmonic_data(
            self._blueprint.axis_map,
            self._blueprint.source_key,
            self._blueprint.target_key,
        )
        self._chord_timeline.set_chords(self._blueprint.original_chords, self._blueprint.inverted_chords)
        self._prompt_edit.setPlainText(self._blueprint.ace_step_prompt)
        self._log_box.setPlainText("\n".join(self._blueprint.transformation_notes))

    def _open_model_manager(self) -> None:
        dlg = ModelManagerDialog(self._device, self._remote_api_url, self._ai_python_path, self)
        if dlg.exec():
            self._remote_api_url = dlg.remote_api_url()
            self._ai_python_path = dlg.ai_python_path()
            self._device = detect_device_profile()
            self._hw_pill.setText(self._device.summary_line())

    def _switch_channel(self, ch: str) -> None:
        self._btn_ch_a.setChecked(ch == "A")
        self._btn_ch_b.setChecked(ch == "B")
        self._btn_ch_g.setChecked(ch == "G")
        self._waveform.set_active_channel(ch)
        self._player.select_channel(ch)

    def _start_generation(self) -> None:
        if self._source_path is None:
            return
        if self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning:
            return

        cfg = self._current_transform_config()
        req = GenerationRequest(
            model_id=str(self._cmb_model.currentData()),
            conditioning_mode=str(self._cmb_cond.currentData()),
            seed=int(self._spn_seed.value()),
            remote_api_url=self._remote_api_url,
            custom_prompt_override=self._prompt_edit.toPlainText().strip(),
        )
        out_dir = self._work_dir / f"gen_seed_{cfg.seed}"
        payload = {
            "input_path": str(self._source_path),
            "output_dir": str(out_dir),
            "transform_config": cfg.to_dict(),
            "gen_request": req.__dict__,
            "target_lufs": float(self._spn_lufs.value()),
            "min_originality_pct": 72.0,
            "auto_escalate": bool(self._chk_auto_escalate.isChecked()),
            "export_stems": bool(self._chk_stems.isChecked()),
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(payload, tmp, ensure_ascii=False)
            self._payload_tmp = Path(tmp.name)

        self._btn_generate.setEnabled(False)
        self._btn_cancel.setEnabled(True)
        self._progress.setValue(4)
        self._worker_raw_log = []
        self._status_lbl.setText("Iniciando subproceso aislado de generación...")

        prefer_ai = req.model_id != "studio-hybrid-synth"
        prog, args, env_extra = build_worker_command(
            "generate",
            self._payload_tmp,
            prefer_ai_python=prefer_ai,
            preferred_python=self._ai_python_path,
        )
        self._proc = QProcess(self)
        if env_extra:
            qenv = QProcessEnvironment.systemEnvironment()
            for k, v in env_extra.items():
                qenv.insert(k, v)
            self._proc.setProcessEnvironment(qenv)
        self._proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._proc.readyReadStandardOutput.connect(self._on_worker_output)
        self._proc.finished.connect(self._on_worker_finished)
        self._proc.start(prog, args)

    def _cancel_worker(self) -> None:
        if self._proc is not None and self._proc.state() != QProcess.ProcessState.NotRunning:
            self._proc.kill()
            self._status_lbl.setText("Generación cancelada por el usuario.")
            self._btn_generate.setEnabled(True)
            self._btn_cancel.setEnabled(False)

    def _on_worker_output(self) -> None:
        if self._proc is None:
            return
        raw = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="ignore")
        for line in raw.splitlines():
            ev = parse_event(line)
            if not ev:
                if line.strip():
                    self._worker_raw_log.append(line)
                continue
            etype = ev.get("type")
            if etype == "progress":
                self._progress.setValue(int(round(float(ev.get("value", 0.0)) * 100)))
                self._status_lbl.setText(str(ev.get("message", "")))
            elif etype == "result" and "summary" in ev:
                self._apply_generation_summary(ev["summary"])
            elif etype == "error":
                err_msg = str(ev.get("message", "Error interno"))
                tb = str(ev.get("traceback", ""))
                self._worker_raw_log.append(f"ERROR: {err_msg}")
                if tb:
                    self._worker_raw_log.append(tb)
                self._log_box.setPlainText("\n".join(self._worker_raw_log))
                QMessageBox.critical(self, "Error en generación", err_msg)

    def _on_worker_finished(self, exit_code: int, _status) -> None:
        if self._payload_tmp:
            self._payload_tmp.unlink(missing_ok=True)
            self._payload_tmp = None
        self._btn_generate.setEnabled(True)
        self._btn_cancel.setEnabled(False)
        if exit_code != 0:
            self._status_lbl.setText("El subproceso finalizó con error. Revisá el registro.")
            if self._worker_raw_log:
                self._log_box.setPlainText("\n".join(self._worker_raw_log))

    def _apply_generation_summary(self, summary: dict) -> None:
        self._last_summary = summary
        master_path = Path(summary["master_wav_path"])
        guide_path = Path(summary["guide_wav_path"])

        if master_path.exists():
            mbuf = load_audio(master_path, target_sr=TARGET_SR)
            mpeaks = compute_waveform_peaks(mbuf.samples, num_bins=1200)
            self._waveform.set_generated_peaks(mpeaks, mbuf.duration)
            self._player.set_track("B", master_path)
            self._player.set_track("G", guide_path)
            self._switch_channel("B")

        audit_dict = summary["audit"]
        audit = OriginalityAudit(**audit_dict)
        mastering = MasteringReport(**summary["mastering"])
        self._audit_panel.update_audit(audit, mastering)

        notes = list(summary.get("notes", [])) + list(summary.get("blueprint", {}).get("transformation_notes", []))
        self._log_box.setPlainText("\n".join(notes))

        for b in (self._btn_exp_wav, self._btn_exp_midi, self._btn_exp_cert):
            b.setEnabled(True)

    def _export_master_audio(self) -> None:
        if not self._last_summary:
            return
        src = Path(self._last_summary["master_wav_path"])
        out_file, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar Master Estéreo 48 kHz",
            str(Path.home() / "InverseMusic_Master_48k.wav"),
            "WAV 24-bit (*.wav);;FLAC Sin Pérdida (*.flac)",
        )
        if not out_file:
            return
        target = Path(out_file)
        if target.suffix.lower() == ".flac":
            buf = load_audio(src, target_sr=TARGET_SR)
            save_audio(target, buf.samples, TARGET_SR)
        else:
            shutil.copy2(src, target)
        QMessageBox.information(self, "Exportado", f"Master guardado en:\n{target}")

    def _export_midi(self) -> None:
        if not self._last_summary:
            return
        src = Path(self._last_summary["midi_path"])
        out_file, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar MIDI Multipista para DAW",
            str(Path.home() / "InverseMusic_Arrangement.mid"),
            "Standard MIDI File (*.mid)",
        )
        if out_file:
            shutil.copy2(src, out_file)
            QMessageBox.information(self, "MIDI Exportado", f"Archivo MIDI multipista guardado en:\n{out_file}")

    def _export_certificate(self) -> None:
        if not self._last_summary:
            return
        src = Path(self._last_summary["audit_md_path"])
        out_file, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar Certificado de Auditoría Anti-Copyright",
            str(Path.home() / "InverseMusic_Audit_Certificate.md"),
            "Markdown Report (*.md);;JSON Report (*.json)",
        )
        if out_file:
            if out_file.lower().endswith(".json"):
                shutil.copy2(self._last_summary["audit_json_path"], out_file)
            else:
                shutil.copy2(src, out_file)
            QMessageBox.information(self, "Certificado Guardado", f"Reporte guardado en:\n{out_file}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self._cancel_worker()
        self._player.stop()
        super().closeEvent(event)
