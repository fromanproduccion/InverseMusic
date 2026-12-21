"""Orquestador End-to-End de InverseMusic con Auto-Escalamiento Anti-Copyright y Exportación Completa."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from inversemusic.core.acestep_backend import (
    GenerationRequest,
    generate_neural_or_hybrid_audio,
    get_model_spec,
)
from inversemusic.core.audio_io import TARGET_SR, AudioBuffer, load_audio, save_audio
from inversemusic.core.copyright_auditor import OriginalityAudit, audit_originality, export_audit_certificate
from inversemusic.core.device import DeviceProfile, detect_device_profile
from inversemusic.core.harmony_engine import TransformConfig, TransformedBlueprint, transform_musical_dna
from inversemusic.core.mastering import MasteringReport, master_stereo_audio
from inversemusic.core.midi_exporter import export_blueprint_midi
from inversemusic.core.mir_analyzer import MusicalDNA, analyze_audio
from inversemusic.core.synth_engine import render_studio_arrangement


@dataclass
class PipelineResult:
    """Resultado completo de una ejecución de InverseMusic."""

    source_path: str
    output_dir: str
    master_wav_path: str
    guide_wav_path: str
    midi_path: str
    audit_json_path: str
    audit_md_path: str
    dna: MusicalDNA
    blueprint: TransformedBlueprint
    mastering: MasteringReport
    audit: OriginalityAudit
    engine_used: str
    attempts: int
    notes: List[str] = field(default_factory=list)
    stems_paths: Dict[str, str] = field(default_factory=dict)

    def to_summary_dict(self) -> dict:
        return {
            "source_path": self.source_path,
            "output_dir": self.output_dir,
            "master_wav_path": self.master_wav_path,
            "guide_wav_path": self.guide_wav_path,
            "midi_path": self.midi_path,
            "audit_json_path": self.audit_json_path,
            "audit_md_path": self.audit_md_path,
            "stems_paths": self.stems_paths,
            "engine_used": self.engine_used,
            "attempts": self.attempts,
            "notes": self.notes,
            "dna": self.dna.to_dict(),
            "blueprint": self.blueprint.to_dict(),
            "mastering": self.mastering.to_dict(),
            "audit": self.audit.to_dict(),
        }


def run_inverse_pipeline(
    input_audio_path: str | Path,
    output_dir: str | Path,
    transform_config: Optional[TransformConfig] = None,
    gen_request: Optional[GenerationRequest] = None,
    target_lufs: float = -14.0,
    min_originality_pct: float = 70.0,
    auto_escalate: bool = True,
    export_stems: bool = False,
    precomputed_dna: Optional[MusicalDNA] = None,
    device: Optional[DeviceProfile] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> PipelineResult:
    """Ejecuta el flujo completo: Carga -> MIR -> Inversión Armónica -> Guía/MIDI -> Generación -> Mastering -> Auditoría."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cfg = transform_config or TransformConfig()
    req = gen_request or GenerationRequest()
    dev = device or detect_device_profile()

    if progress_cb:
        progress_cb(0.05, "Cargando y decodificando canción de referencia a 48 kHz...")
    source_buf = load_audio(input_audio_path, target_sr=TARGET_SR)

    if precomputed_dna is not None:
        dna = precomputed_dna
    else:
        if progress_cb:
            progress_cb(0.14, "Extrayendo ADN musical (HPSS, BPM, tonalidad, acordes Viterbi, melodía)...")
        dna = analyze_audio(source_buf)

    all_notes: List[str] = []
    max_attempts = 2 if auto_escalate else 1
    best_bundle = None

    for attempt in range(1, max_attempts + 1):
        cur_cfg = TransformConfig(**cfg.to_dict())
        cur_req = GenerationRequest(**req.__dict__)
        if attempt > 1:
            # Auto-escalamiento anti-copyright si el primer intento quedó bajo el umbral
            cur_cfg.strategy = "anti_match_pro"
            cur_cfg.transpose_semitones = ((cur_cfg.transpose_semitones + 5) % 9) - 4 or 4
            cur_cfg.bpm_shift_percent = 7.5 if cur_cfg.bpm_shift_percent >= 0 else -7.5
            cur_cfg.invert_melody = True
            cur_cfg.rhythmic_displacement_beats = 0.75
            cur_cfg.seed = cfg.seed + 101 * attempt
            cur_req.seed = req.seed + 101 * attempt
            cur_req.guide_strength = min(cur_req.guide_strength, 0.42)
            all_notes.append(
                f"Auto-escalamiento (intento {attempt}): se reforzó la transformación armónica/rítmica para maximizar originalidad."
            )

        if progress_cb:
            progress_cb(0.26, f"Aplicando {cur_cfg.strategy} y optimizando voice-leading (intento {attempt})...")
        blueprint = transform_musical_dna(dna, cur_cfg)

        midi_path = out_path / "inverse_arrangement.mid"
        export_blueprint_midi(blueprint, midi_path)

        if progress_cb:
            progress_cb(0.38, "Renderizando pista guía invertida (100% nueva, 0% samples originales)...")
        stems = render_studio_arrangement(
            blueprint,
            sr=TARGET_SR,
            seed=cur_cfg.seed,
            progress_cb=(
                (lambda p, m: progress_cb(0.38 + 0.24 * p, m)) if progress_cb else None
            ),
        )
        guide_wav_path = out_path / "inverse_guide_48k.wav"
        save_audio(guide_wav_path, stems["mix"], TARGET_SR)

        raw_gen_path = out_path / "inverse_raw_gen.wav"
        gen_samples, gen_sr, engine_used, backend_notes = generate_neural_or_hybrid_audio(
            blueprint=blueprint,
            guide_audio=stems["mix"],
            guide_wav_path=guide_wav_path,
            out_wav_path=raw_gen_path,
            req=cur_req,
            device=dev,
            progress_cb=(
                (lambda p, m: progress_cb(0.62 + 0.18 * p, m)) if progress_cb else None
            ),
        )
        all_notes.extend(backend_notes)

        if progress_cb:
            progress_cb(0.83, f"Aplicando cadena de mastering profesional ({target_lufs:.1f} LUFS / -1.0 dBTP)...")
        mastered, master_report = master_stereo_audio(
            gen_samples,
            sr=gen_sr,
            target_lufs=target_lufs,
            ceiling_dbtp=-1.0,
        )
        master_wav_path = out_path / "inverse_master_48k.wav"
        save_audio(master_wav_path, mastered, gen_sr, subtype="PCM_24")

        stems_paths: Dict[str, str] = {}
        if export_stems:
            stems_dir = out_path / "stems"
            stems_dir.mkdir(exist_ok=True)
            for name, arr in stems.items():
                if name == "mix":
                    continue
                sp = stems_dir / f"{name}.wav"
                save_audio(sp, arr, TARGET_SR)
                stems_paths[name] = str(sp)

        if progress_cb:
            progress_cb(0.92, "Ejecutando auditoría anti-copyright de 5 ejes...")
        spec = get_model_spec(dev.recommended_model_id if cur_req.model_id == "auto" else cur_req.model_id)
        gen_buf = AudioBuffer(samples=mastered, sample_rate=gen_sr, source_path=str(master_wav_path))
        audit = audit_originality(
            source_audio=source_buf,
            generated_audio=gen_buf,
            source_dna=dna,
            blueprint=blueprint,
            engine_used=engine_used,
            model_license=spec.license_name,
        )

        bundle = (blueprint, master_report, audit, engine_used, attempt, midi_path, guide_wav_path, master_wav_path, stems_paths)
        if best_bundle is None or audit.overall_originality_pct > best_bundle[2].overall_originality_pct:
            best_bundle = bundle

        if audit.overall_originality_pct >= min_originality_pct:
            break

    assert best_bundle is not None
    blueprint, master_report, audit, engine_used, attempts, midi_path, guide_wav_path, master_wav_path, stems_paths = best_bundle

    audit_json_path, audit_md_path = export_audit_certificate(
        audit=audit,
        dna=dna,
        blueprint=blueprint,
        mastering=master_report,
        output_dir=out_path,
    )
    if progress_cb:
        progress_cb(1.0, f"Listo · Originalidad {audit.overall_originality_pct:.1f}% ({audit.risk_label_es})")

    return PipelineResult(
        source_path=str(input_audio_path),
        output_dir=str(out_path),
        master_wav_path=str(master_wav_path),
        guide_wav_path=str(guide_wav_path),
        midi_path=str(midi_path),
        audit_json_path=str(audit_json_path),
        audit_md_path=str(audit_md_path),
        dna=dna,
        blueprint=blueprint,
        mastering=master_report,
        audit=audit,
        engine_used=engine_used,
        attempts=attempts,
        notes=all_notes,
        stems_paths=stems_paths,
    )
