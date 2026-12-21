"""Interfaz de línea de comandos (CLI) de InverseMusic para procesamiento batch y automatización."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from inversemusic import __version__
from inversemusic.core.acestep_backend import GenerationRequest
from inversemusic.core.device import detect_device_profile
from inversemusic.core.harmony_engine import STRATEGY_METADATA, TransformConfig
from inversemusic.core.pipeline import run_inverse_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="inversemusic-cli",
        description="InverseMusic — Generador profesional con Armonías Inversas (ACE-Step 1.5 XL MIT + Auditoría Anti-Copyright).",
    )
    p.add_argument("input_audio", nargs="?", help="Ruta de la canción de entrada (WAV, FLAC, MP3, M4A, OGG).")
    p.add_argument("-o", "--output", default="output_inverse", help="Carpeta de salida (default: ./output_inverse).")
    p.add_argument(
        "-s",
        "--strategy",
        default="anti_match_pro",
        choices=list(STRATEGY_METADATA.keys()),
        help="Estrategia armónica inversa.",
    )
    p.add_argument("--transpose", type=int, default=3, help="Transposición adicional en semitonos (-6..+6).")
    p.add_argument("--bpm-shift", type=float, default=5.5, help="Cambio de BPM en porcentaje (ej. 5.5 o -6.0).")
    p.add_argument(
        "--style",
        default="auto",
        choices=["auto", "synthwave", "neo_soul", "cinematic_pop", "deep_house", "acoustic_indie"],
        help="Paleta de re-orquestación.",
    )
    p.add_argument(
        "--model",
        default="auto",
        choices=["auto", "acestep-v15-xl-turbo", "acestep-v15-turbo", "studio-hybrid-synth"],
        help="Motor de generación.",
    )
    p.add_argument("--conditioning", default="inverted_guide", choices=["inverted_guide", "pure_blueprint"])
    p.add_argument("--guide-strength", type=float, default=0.48, help="Fuerza sobre la guía invertida (0.25..0.65).")
    p.add_argument("--lufs", type=float, default=-14.0, help="Sonoridad objetivo de mastering (LUFS).")
    p.add_argument("--seed", type=int, default=42, help="Semilla determinística.")
    p.add_argument("--stems", action="store_true", help="Exportar stems individuales (chords, bass, melody, drums).")
    p.add_argument("--remote-api", default="", help="URL de servidor ACE-Step 1.5 REST (opcional).")
    p.add_argument("--info", action="store_true", help="Muestra información de hardware y modelos recomendados.")
    p.add_argument("--version", action="version", version=f"InverseMusic {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.info or not args.input_audio:
        dev = detect_device_profile()
        print(f"InverseMusic v{__version__}")
        print(f"Hardware: {dev.summary_line()}")
        print(f"PyTorch: {dev.torch_available} | Diffusers: {dev.diffusers_available} | ACE-Step: {dev.acestep_available}")
        if not args.input_audio:
            return 0

    cfg = TransformConfig(
        strategy=args.strategy,
        transpose_semitones=args.transpose,
        bpm_shift_percent=args.bpm_shift,
        reorchestrate_style=args.style,
        seed=args.seed,
    )
    req = GenerationRequest(
        model_id=args.model,
        conditioning_mode=args.conditioning,
        guide_strength=args.guide_strength,
        seed=args.seed,
        remote_api_url=args.remote_api,
    )

    def _on_progress(val: float, msg: str) -> None:
        pct = int(round(val * 100))
        print(f"[{pct:3d}%] {msg}", flush=True)

    result = run_inverse_pipeline(
        input_audio_path=Path(args.input_audio),
        output_dir=Path(args.output),
        transform_config=cfg,
        gen_request=req,
        target_lufs=args.lufs,
        export_stems=args.stems,
        progress_cb=_on_progress,
    )

    print("\n=== RESUMEN INVERSEMUSIC ===")
    print(f"Tonalidad:    {result.blueprint.source_key}  →  {result.blueprint.target_key}")
    print(f"Tempo:        {result.blueprint.source_bpm:.1f} BPM  →  {result.blueprint.target_bpm:.1f} BPM")
    print(f"Motor:        {result.engine_used}")
    print(f"Originalidad: {result.audit.overall_originality_pct:.1f}% ({result.audit.risk_label_es})")
    print(f"Mastering:    {result.mastering.integrated_lufs:.2f} LUFS | True Peak {result.mastering.true_peak_dbtp:.2f} dBTP")
    print(f"Master WAV:   {result.master_wav_path}")
    print(f"MIDI DAW:     {result.midi_path}")
    print(f"Certificado:  {result.audit_md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
