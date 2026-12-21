"""Suite integral de pruebas unitarias, integración, audio DSP, teoría musical, auditoría y humo GUI."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from inversemusic.core.acestep_backend import GenerationRequest
from inversemusic.core.audio_io import TARGET_SR, AudioBuffer, compute_waveform_peaks, load_audio, save_audio
from inversemusic.core.copyright_auditor import audit_originality
from inversemusic.core.device import detect_device_profile
from inversemusic.core.harmony_engine import (
    STRATEGY_METADATA,
    TransformConfig,
    build_negative_axis_map,
    identify_chord_from_pcs,
    negative_harmony_pc,
    transform_musical_dna,
)
from inversemusic.core.mastering import master_stereo_audio, measure_lufs_bs1770
from inversemusic.core.midi_exporter import export_blueprint_midi
from inversemusic.core.mir_analyzer import analyze_audio
from inversemusic.core.pipeline import run_inverse_pipeline


def _make_synthetic_song(
    chords_midi: list[list[int]],
    melody_midi: list[int],
    bpm: float = 120.0,
    sr: int = TARGET_SR,
) -> AudioBuffer:
    """Sintetiza una canción de prueba limpia con acordes, bajo, melodía y pulso de batería."""
    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * 4.0
    total_sec = len(chords_midi) * bar_sec
    n_total = int(total_sec * sr)
    stereo = np.zeros((n_total, 2), dtype=np.float32)

    for b_idx, notes in enumerate(chords_midi):
        i0 = int(b_idx * bar_sec * sr)
        i1 = min(n_total, int((b_idx + 1) * bar_sec * sr))
        t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        env = np.minimum(1.0, t / 0.02) * np.exp(-t * 0.45)

        bar_sig = np.zeros_like(t)
        # Acordes
        for m in notes:
            hz = 440.0 * (2.0 ** ((m - 69) / 12.0))
            bar_sig += 0.16 * (np.sin(2.0 * np.pi * hz * t) + 0.35 * np.sin(4.0 * np.pi * hz * t))
        # Bajo
        bass_hz = 440.0 * (2.0 ** ((notes[0] - 12 - 69) / 12.0))
        bar_sig += 0.24 * np.sin(2.0 * np.pi * bass_hz * t)
        stereo[i0:i1, 0] += bar_sig * env
        stereo[i0:i1, 1] += bar_sig * env * 0.96

        # Pulso percusivo en cada tiempo
        for beat in range(4):
            kb0 = i0 + int(beat * beat_sec * sr)
            klen = min(int(0.12 * sr), n_total - kb0)
            if klen > 0:
                tk = np.arange(klen, dtype=np.float32) / float(sr)
                kick = np.sin(2.0 * np.pi * (55.0 + 90.0 * np.exp(-tk * 35.0)) * tk) * np.exp(-tk * 14.0) * 0.35
                stereo[kb0 : kb0 + klen, 0] += kick
                stereo[kb0 : kb0 + klen, 1] += kick

    # Melodía en blancas
    step_sec = beat_sec * 2.0
    for idx, m in enumerate(melody_midi):
        i0 = int(idx * step_sec * sr)
        i1 = min(n_total, int((idx + 0.9) * step_sec * sr))
        if i0 >= n_total:
            break
        t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        hz = 440.0 * (2.0 ** ((m - 69) / 12.0))
        lead = 0.20 * np.sin(2.0 * np.pi * hz * t) * np.minimum(1.0, t / 0.015) * np.exp(-t * 1.1)
        stereo[i0:i1, 0] += lead
        stereo[i0:i1, 1] += lead

    peak = float(np.max(np.abs(stereo)) + 1e-8)
    stereo = (stereo / peak * 0.8).astype(np.float32)
    return AudioBuffer(samples=stereo, sample_rate=sr, source_path="synthetic_test.wav")


def test_negative_harmony_exact_theory() -> None:
    """Verifica la fórmula exacta de Ernst Levy / Jacob Collier en Do Mayor (T=0)."""
    # Involución: aplicar dos veces vuelve al pitch class original
    for tonic in range(12):
        for pc in range(12):
            assert negative_harmony_pc(negative_harmony_pc(pc, tonic), tonic) == pc

    # En Do Mayor (T=0): C(0) <-> G(7), E(4) <-> Eb(3), B(11) <-> Ab(8), D(2) <-> F(5), A(9) <-> Bb(10)
    assert negative_harmony_pc(0, 0) == 7
    assert negative_harmony_pc(4, 0) == 3
    assert negative_harmony_pc(7, 0) == 0
    assert negative_harmony_pc(11, 0) == 8
    assert negative_harmony_pc(2, 0) == 5

    # C Major {0, 4, 7} -> {7, 3, 0} = C minor!
    c_inv = [negative_harmony_pc(p, 0) for p in (0, 4, 7)]
    root, qual, _ = identify_chord_from_pcs(c_inv, preferred_root=0)
    assert (root, qual) == (0, "min")

    # G Major {7, 11, 2} -> {0, 8, 5} = F minor!
    g_inv = [negative_harmony_pc(p, 0) for p in (7, 11, 2)]
    root_g, qual_g, _ = identify_chord_from_pcs(g_inv, preferred_root=5)
    assert (root_g, qual_g) == (5, "min")

    # Am {9, 0, 4} -> {10, 7, 3} = Eb Major!
    am_inv = [negative_harmony_pc(p, 0) for p in (9, 0, 4)]
    root_am, qual_am, _ = identify_chord_from_pcs(am_inv, preferred_root=3)
    assert (root_am, qual_am) == (3, "maj")

    axis = build_negative_axis_map(0)
    assert len(axis.pairs) == 6


def test_mir_analysis_and_all_strategies() -> None:
    """Verifica detección MIR de tonalidad/BPM/acordes y las 5 estrategias armónicas."""
    # Progresión pop clásica en C Major: C - G - Am - F (2 vueltas = 8 compases @ 120 BPM)
    prog = [
        [60, 64, 67],
        [55, 59, 62],
        [57, 60, 64],
        [53, 57, 60],
    ] * 2
    mel = [72, 74, 76, 74, 71, 72, 74, 71, 69, 72, 76, 72, 69, 67, 65, 64]
    buf = _make_synthetic_song(prog, mel, bpm=120.0)

    dna = analyze_audio(buf)
    assert 112.0 <= dna.bpm <= 128.0
    assert dna.key_root_pc == 0 and dna.key_mode == "major"
    assert len(dna.chords) >= 7
    assert len(dna.melody) >= 4

    for strategy in STRATEGY_METADATA:
        cfg = TransformConfig(strategy=strategy, transpose_semitones=3, bpm_shift_percent=5.0)
        bp = transform_musical_dna(dna, cfg)
        assert len(bp.inverted_chords) == len(bp.original_chords)
        assert len(bp.voicings) == len(bp.inverted_chords)
        assert bp.ace_step_prompt
        if strategy in ("negative_harmony", "anti_match_pro", "modal_mirror"):
            assert bp.target_key_mode == "minor"


def test_audio_io_mastering_and_midi(tmp_path: Path) -> None:
    """Verifica WAV/FLAC, mastering -14 LUFS / -1.0 dBTP sin clipping y MIDI multipista."""
    prog = [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]]
    buf = _make_synthetic_song(prog, [72, 74, 76, 74, 71, 72, 69, 65], bpm=118.0)

    wav_p = save_audio(tmp_path / "test.wav", buf.samples, TARGET_SR)
    flac_p = save_audio(tmp_path / "test.flac", buf.samples, TARGET_SR)
    loaded = load_audio(wav_p, target_sr=TARGET_SR)
    loaded_flac = load_audio(flac_p, target_sr=TARGET_SR)
    assert loaded.samples.shape[1] == 2
    assert loaded_flac.samples.shape[1] == 2
    assert len(compute_waveform_peaks(loaded.samples, 200)) == 200

    mastered, report = master_stereo_audio(buf.samples, sr=TARGET_SR, target_lufs=-14.0, ceiling_dbtp=-1.0)
    assert np.all(np.isfinite(mastered))
    assert report.true_peak_dbtp <= -0.95
    assert -16.5 <= measure_lufs_bs1770(mastered, TARGET_SR) <= -12.0

    dna = analyze_audio(buf)
    bp = transform_musical_dna(dna, TransformConfig(strategy="anti_match_pro"))
    midi_p = export_blueprint_midi(bp, tmp_path / "out.mid")
    raw = midi_p.read_bytes()
    assert raw[:4] == b"MThd"
    assert raw.count(b"MTrk") == 6


def test_end_to_end_pipeline_and_copyright_auditor(tmp_path: Path) -> None:
    """Prueba integral del pipeline completo y verifica que el auditor distingue original vs inverso."""
    prog = [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]] * 2
    mel = [72, 74, 76, 79, 76, 74, 72, 71, 69, 72, 74, 72, 69, 67, 65, 64]
    src_buf = _make_synthetic_song(prog, mel, bpm=122.0)
    src_path = save_audio(tmp_path / "source_pop.wav", src_buf.samples, TARGET_SR)

    out_dir = tmp_path / "result_pop"
    res = run_inverse_pipeline(
        input_audio_path=src_path,
        output_dir=out_dir,
        transform_config=TransformConfig(strategy="anti_match_pro", transpose_semitones=3, bpm_shift_percent=6.0),
        gen_request=GenerationRequest(model_id="studio-hybrid-synth", seed=77),
        export_stems=True,
    )

    assert Path(res.master_wav_path).exists()
    assert Path(res.midi_path).exists()
    assert Path(res.audit_json_path).exists()
    assert Path(res.audit_md_path).exists()
    assert set(res.stems_paths.keys()) == {"chords", "bass", "melody", "drums"}
    assert res.mastering.true_peak_dbtp <= -0.95
    assert res.audit.overall_originality_pct >= 70.0
    assert res.audit.risk_level in ("LOW", "MODERATE")

    # Control negativo: comparar la canción consigo misma DEBE dar riesgo ALTO / baja originalidad
    self_audit = audit_originality(src_buf, src_buf, res.dna, res.blueprint, engine_used="identity-test")
    assert self_audit.harmonic_distance_pct < 5.0
    assert self_audit.melodic_contour_distance_pct < 5.0
    assert self_audit.spectral_fingerprint_distance_pct < 5.0
    assert self_audit.overall_originality_pct < 35.0
    assert self_audit.risk_level == "HIGH"


def test_device_profile_and_gui_smoke() -> None:
    """Verifica perfil de hardware y arranque offscreen de la interfaz PySide6."""
    dev = detect_device_profile()
    assert dev.backend in ("cuda", "mps", "cpu")
    assert dev.summary_line()

    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    from inversemusic.ui.main_window import MainWindow
    from inversemusic.ui.model_dialog import ModelManagerDialog

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    dlg = ModelManagerDialog(dev, parent=win)
    dlg.close()
    win.close()
    assert app is not None


def test_portable_model_import_and_worker_cmd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifica importación de carpeta de modelo descargada y despacho de worker."""
    from inversemusic.core.acestep_backend import find_installed_model_dir, import_model_folder, is_model_installed
    from inversemusic.core.runtime_python import build_worker_command

    models_dir = tmp_path / "models_home"
    monkeypatch.setenv("INVERSEMUSIC_MODELS_DIR", str(models_dir))

    # Simula carpeta descargada manualmente desde Hugging Face
    dl_dir = tmp_path / "acestep-v15-xl-turbo-diffusers"
    dl_dir.mkdir()
    (dl_dir / "model_index.json").write_text('{"_class_name": "AceStepPipeline"}', encoding="utf-8")

    imported = import_model_folder("acestep-v15-xl-turbo", dl_dir)
    assert imported.exists()
    assert is_model_installed("acestep-v15-xl-turbo")
    assert find_installed_model_dir("acestep-v15-xl-turbo") is not None

    prog, args, _ = build_worker_command("generate", tmp_path / "payload.json", prefer_ai_python=False)
    assert prog
    assert "--payload-file" in args
