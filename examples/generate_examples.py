"""Genera 3 ejemplos musicales completos (Entrada Original -> InverseMusic Master + MIDI + Certificado) y captura la UI."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from inversemusic.core.acestep_backend import GenerationRequest
from inversemusic.core.audio_io import TARGET_SR, save_audio
from inversemusic.core.harmony_engine import TransformConfig
from inversemusic.core.mastering import master_stereo_audio
from inversemusic.core.pipeline import run_inverse_pipeline


def _midi_hz(m: int) -> float:
    return float(440.0 * (2.0 ** ((m - 69) / 12.0)))


def synthesize_reference_song(
    chords_midi: list[list[int]],
    melody_notes: list[tuple[float, float, int]],
    bpm: float,
    sr: int = TARGET_SR,
    four_on_floor: bool = False,
) -> np.ndarray:
    """Genera una canción de referencia rica y musical (piano/synth, bajo, lead y batería) para demostrar la transformación."""
    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * 4.0
    total_sec = len(chords_midi) * bar_sec
    n_total = int(total_sec * sr)
    stereo = np.zeros((n_total, 2), dtype=np.float32)
    rng = np.random.default_rng(123)

    for b_idx, notes in enumerate(chords_midi):
        i0 = int(b_idx * bar_sec * sr)
        i1 = min(n_total, int((b_idx + 1) * bar_sec * sr))
        t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        env = np.minimum(1.0, t / 0.015) * np.exp(-t * 0.55)

        l_ch = np.zeros_like(t)
        r_ch = np.zeros_like(t)
        for k, m in enumerate(notes):
            hz = _midi_hz(m)
            wave = 0.16 * (
                np.sin(2.0 * np.pi * hz * t)
                + 0.42 * np.sin(4.0 * np.pi * hz * t) * np.exp(-t * 2.2)
                + 0.18 * np.sin(6.0 * np.pi * hz * t) * np.exp(-t * 4.0)
            )
            pan = -0.35 + 0.7 * (k / max(1, len(notes) - 1))
            l_ch += wave * np.sqrt(0.5 * (1.0 - pan))
            r_ch += wave * np.sqrt(0.5 * (1.0 + pan))

        # Bajo en la fundamental
        bass_hz = _midi_hz(notes[0] - 12)
        bass = 0.28 * (np.sin(2.0 * np.pi * bass_hz * t) + 0.25 * np.sin(4.0 * np.pi * bass_hz * t)) * np.exp(-t * 0.8)
        stereo[i0:i1, 0] += (l_ch * env + bass).astype(np.float32)
        stereo[i0:i1, 1] += (r_ch * env + bass).astype(np.float32)

        # Batería de referencia
        for beat in range(4):
            pos = i0 + int(beat * beat_sec * sr)
            if four_on_floor or beat in (0, 2):
                klen = min(int(0.18 * sr), n_total - pos)
                if klen > 0:
                    tk = np.arange(klen, dtype=np.float32) / float(sr)
                    kick = np.sin(2.0 * np.pi * (52.0 + 100.0 * np.exp(-tk * 38.0)) * tk) * np.exp(-tk * 12.0) * 0.36
                    stereo[pos : pos + klen, 0] += kick
                    stereo[pos : pos + klen, 1] += kick
            if beat in (1, 3):
                slen = min(int(0.14 * sr), n_total - pos)
                if slen > 0:
                    ts = np.arange(slen, dtype=np.float32) / float(sr)
                    snare = (
                        np.sin(2.0 * np.pi * 190.0 * ts) * np.exp(-ts * 20.0) * 0.16
                        + rng.standard_normal(slen).astype(np.float32) * np.exp(-ts * 18.0) * 0.14
                    )
                    stereo[pos : pos + slen, 0] += snare
                    stereo[pos : pos + slen, 1] += snare

    for b_start, b_dur, midi_p in melody_notes:
        i0 = int(b_start * beat_sec * sr)
        i1 = min(n_total, int((b_start + b_dur) * beat_sec * sr))
        if i0 >= n_total or i1 <= i0:
            continue
        t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        hz = _midi_hz(midi_p)
        lead = (
            0.22
            * (np.sin(2.0 * np.pi * hz * t) + 0.35 * np.sin(4.0 * np.pi * hz * t) + 0.12 * np.sin(6.0 * np.pi * hz * t))
            * np.minimum(1.0, t / 0.012)
            * np.exp(-t * 1.1)
        ).astype(np.float32)
        stereo[i0:i1, 0] += lead * 0.95
        stereo[i0:i1, 1] += lead * 1.05

    mastered, _ = master_stereo_audio(stereo, sr=sr, target_lufs=-14.0, ceiling_dbtp=-1.0)
    return mastered


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_root = repo_root / "examples" / "results"
    out_root.mkdir(parents=True, exist_ok=True)

    scenarios = [
        {
            "slug": "01_pop_synth_anthem_C_major",
            "title": "Pop-Synth Anthem (C Major → Eb Minor · Anti-Copyright Pro)",
            "bpm": 122.0,
            "four_on_floor": False,
            # C - G - Am - F (2 vueltas = 8 compases)
            "chords": [[60, 64, 67], [55, 59, 62], [57, 60, 64], [53, 57, 60]] * 2,
            "melody": [
                (0.0, 1.5, 72), (1.5, 1.5, 76), (3.0, 1.0, 79),
                (4.0, 1.5, 74), (5.5, 1.5, 71), (7.0, 1.0, 74),
                (8.0, 1.5, 72), (9.5, 1.5, 76), (11.0, 1.0, 72),
                (12.0, 2.0, 69), (14.0, 2.0, 67),
                (16.0, 1.5, 72), (17.5, 1.5, 76), (19.0, 1.0, 81),
                (20.0, 1.5, 79), (21.5, 1.5, 74), (23.0, 1.0, 71),
                (24.0, 1.5, 72), (25.5, 1.5, 76), (27.0, 1.0, 74),
                (28.0, 2.0, 69), (30.0, 2.0, 72),
            ],
            "config": TransformConfig(
                strategy="anti_match_pro",
                transpose_semitones=3,
                bpm_shift_percent=6.0,
                invert_melody=True,
                reorchestrate_style="synthwave",
                seed=101,
            ),
        },
        {
            "slug": "02_cinematic_lofi_A_minor",
            "title": "Cinematic Lo-Fi Ballad (A Minor → C Major · Armonía Negativa)",
            "bpm": 88.0,
            "four_on_floor": False,
            # Am - F - C - G (2 vueltas = 8 compases)
            "chords": [[57, 60, 64], [53, 57, 60], [60, 64, 67], [55, 59, 62]] * 2,
            "melody": [
                (0.0, 2.0, 69), (2.0, 1.0, 72), (3.0, 1.0, 76),
                (4.0, 2.0, 72), (6.0, 2.0, 69),
                (8.0, 2.0, 67), (10.0, 1.0, 72), (11.0, 1.0, 74),
                (12.0, 2.0, 71), (14.0, 2.0, 67),
                (16.0, 2.0, 69), (18.0, 1.5, 72), (19.5, 0.5, 74),
                (20.0, 2.0, 76), (22.0, 2.0, 72),
                (24.0, 2.0, 74), (26.0, 2.0, 72),
                (28.0, 4.0, 71),
            ],
            "config": TransformConfig(
                strategy="negative_harmony",
                transpose_semitones=3,
                bpm_shift_percent=5.5,
                invert_melody=True,
                reorchestrate_style="neo_soul",
                seed=202,
            ),
        },
        {
            "slug": "03_deep_house_F_minor",
            "title": "Electronic Deep House (F Minor → G# Major · Anti-Copyright Pro)",
            "bpm": 124.0,
            "four_on_floor": True,
            # Fm - Db - Ab - Eb (2 vueltas = 8 compases)
            "chords": [[53, 56, 60], [49, 53, 56], [56, 60, 63], [51, 55, 58]] * 2,
            "melody": [
                (0.0, 1.5, 68), (1.5, 1.5, 72), (3.0, 1.0, 75),
                (4.0, 2.0, 73), (6.0, 2.0, 72),
                (8.0, 1.5, 68), (9.5, 1.5, 72), (11.0, 1.0, 70),
                (12.0, 2.0, 67), (14.0, 2.0, 70),
                (16.0, 1.5, 68), (17.5, 1.5, 72), (19.0, 1.0, 77),
                (20.0, 2.0, 75), (22.0, 2.0, 73),
                (24.0, 2.0, 72), (26.0, 2.0, 70),
                (28.0, 4.0, 68),
            ],
            "config": TransformConfig(
                strategy="anti_match_pro",
                transpose_semitones=3,
                bpm_shift_percent=5.5,
                invert_melody=True,
                reorchestrate_style="deep_house",
                seed=303,
            ),
        },
    ]

    summary_all = []
    first_case_paths = None

    for sc in scenarios:
        case_dir = out_root / sc["slug"]
        case_dir.mkdir(parents=True, exist_ok=True)

        ref_audio = synthesize_reference_song(
            sc["chords"], sc["melody"], bpm=sc["bpm"], four_on_floor=sc["four_on_floor"]
        )
        src_wav = case_dir / "source_original.wav"
        save_audio(src_wav, ref_audio, TARGET_SR)

        t0 = time.perf_counter()
        res = run_inverse_pipeline(
            input_audio_path=src_wav,
            output_dir=case_dir,
            transform_config=sc["config"],
            gen_request=GenerationRequest(model_id="studio-hybrid-synth", seed=sc["config"].seed),
            target_lufs=-14.0,
            min_originality_pct=72.0,
            auto_escalate=True,
            export_stems=False,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        # Guardar también copias compactas OGG para preview web liviano y FLAC para repo
        from inversemusic.core.audio_io import load_audio

        src_buf = load_audio(src_wav, TARGET_SR)
        mst_buf = load_audio(res.master_wav_path, TARGET_SR)
        save_audio(case_dir / "source_original.ogg", src_buf.samples, TARGET_SR)
        save_audio(case_dir / "inverse_master.ogg", mst_buf.samples, TARGET_SR)

        # Limpiar wavs intermedios pesados en el repo (conservamos los .ogg de alta calidad + .mid + certificados)
        (case_dir / "inverse_raw_gen.wav").unlink(missing_ok=True)
        (case_dir / "inverse_guide_48k.wav").unlink(missing_ok=True)

        if first_case_paths is None:
            first_case_paths = (src_wav, Path(res.master_wav_path), res.to_summary_dict())

        chord_pairs = [
            f"{oc.symbol} ({oc.roman_numeral}) → {ic.symbol} ({ic.roman_numeral})"
            for oc, ic in zip(res.blueprint.original_chords[:4], res.blueprint.inverted_chords[:4])
        ]
        item = {
            "slug": sc["slug"],
            "title": sc["title"],
            "elapsed_sec": elapsed,
            "source_key": res.blueprint.source_key,
            "target_key": res.blueprint.target_key,
            "source_bpm": res.blueprint.source_bpm,
            "target_bpm": res.blueprint.target_bpm,
            "strategy": res.blueprint.strategy_name,
            "arrangement_style": res.blueprint.arrangement_style,
            "chord_pairs_first_4": chord_pairs,
            "audit": res.audit.to_dict(),
            "mastering": res.mastering.to_dict(),
            "ace_step_prompt": res.blueprint.ace_step_prompt,
            "midi_path": str(Path(res.midi_path).relative_to(repo_root)),
            "audit_md_path": str(Path(res.audit_md_path).relative_to(repo_root)),
            "source_ogg": str((case_dir / "source_original.ogg").relative_to(repo_root)),
            "master_ogg": str((case_dir / "inverse_master.ogg").relative_to(repo_root)),
        }
        summary_all.append(item)
        print(
            f"[OK] {sc['slug']} | {res.blueprint.source_key} ({res.blueprint.source_bpm} BPM) -> "
            f"{res.blueprint.target_key} ({res.blueprint.target_bpm} BPM) | "
            f"Originalidad: {res.audit.overall_originality_pct:.1f}% ({res.audit.risk_level}) | "
            f"LUFS: {res.mastering.integrated_lufs:.1f} | {elapsed}s"
        )

    # Capturar screenshot real de la app PySide6 con el Ejemplo 1 cargado y procesado
    if first_case_paths is not None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication

        from inversemusic.ui.main_window import MainWindow
        from inversemusic.ui.theme import STUDIO_STYLESHEET

        app = QApplication.instance() or QApplication([])
        app.setStyleSheet(STUDIO_STYLESHEET)
        win = MainWindow()
        win.resize(1340, 860)
        win.load_source_song(first_case_paths[0])
        win._apply_generation_summary(first_case_paths[2])
        win.show()
        app.processEvents()
        shot_path = repo_root / "docs" / "inversemusic_studio_preview.png"
        win.grab().save(str(shot_path))
        win.close()
        print(f"[OK] Captura real de la UI guardada en {shot_path}")

    # Limpiar WAV grandes del repo dejando OGG 48 kHz + MIDI + Certificados (mantiene el repo liviano y veloz!)
    for sc in scenarios:
        case_dir = out_root / sc["slug"]
        (case_dir / "source_original.wav").unlink(missing_ok=True)
        (case_dir / "inverse_master_48k.wav").unlink(missing_ok=True)

    (out_root / "examples_summary.json").write_text(
        json.dumps(summary_all, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[DONE] Resumen guardado en {out_root / 'examples_summary.json'}")


if __name__ == "__main__":
    main()
