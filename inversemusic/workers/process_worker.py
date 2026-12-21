"""Subproceso worker aislado para análisis MIR, generación neural/híbrida y descarga de ACE-Step 1.5."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from inversemusic.core.acestep_backend import GenerationRequest, download_model, import_model_folder
from inversemusic.core.audio_io import TARGET_SR, load_audio
from inversemusic.core.harmony_engine import TransformConfig, transform_musical_dna
from inversemusic.core.mir_analyzer import analyze_audio
from inversemusic.core.pipeline import run_inverse_pipeline
from inversemusic.workers.protocol import emit_event


def _handle_analyze(payload: dict) -> None:
    input_path = payload["input_path"]
    emit_event("progress", value=0.15, message="Decodificando audio a 48 kHz estéreo...")
    buf = load_audio(input_path, target_sr=TARGET_SR)
    emit_event("progress", value=0.45, message="Analizando BPM, tonalidad, acordes Viterbi y contorno melódico...")
    dna = analyze_audio(buf)
    cfg = TransformConfig(**payload.get("transform_config", {}))
    blueprint = transform_musical_dna(dna, cfg)
    emit_event("progress", value=1.0, message="Análisis MIR completado.")
    emit_event("result", dna=dna.to_dict(), blueprint=blueprint.to_dict())


def _handle_generate(payload: dict) -> None:
    cfg = TransformConfig(**payload.get("transform_config", {}))
    req = GenerationRequest(**payload.get("gen_request", {}))
    result = run_inverse_pipeline(
        input_audio_path=payload["input_path"],
        output_dir=payload["output_dir"],
        transform_config=cfg,
        gen_request=req,
        target_lufs=float(payload.get("target_lufs", -14.0)),
        min_originality_pct=float(payload.get("min_originality_pct", 70.0)),
        auto_escalate=bool(payload.get("auto_escalate", True)),
        export_stems=bool(payload.get("export_stems", False)),
        progress_cb=lambda val, msg: emit_event("progress", value=round(float(val), 3), message=msg),
    )
    emit_event("result", summary=result.to_summary_dict())


def _handle_download_model(payload: dict) -> None:
    model_id = payload["model_id"]
    path = download_model(
        model_id,
        progress_cb=lambda val, msg: emit_event("progress", value=round(float(val), 3), message=msg),
    )
    emit_event("result", model_id=model_id, local_path=str(path))


def _handle_import_model(payload: dict) -> None:
    model_id = payload["model_id"]
    source_folder = payload["source_folder"]
    path = import_model_folder(
        model_id,
        source_folder,
        progress_cb=lambda val, msg: emit_event("progress", value=round(float(val), 3), message=msg),
    )
    emit_event("result", model_id=model_id, local_path=str(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="InverseMusic isolated worker")
    parser.add_argument("--task", required=True, choices=["analyze", "generate", "download_model", "import_model"])
    parser.add_argument("--payload-file", required=True)
    args = parser.parse_args(argv)

    try:
        payload = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
        if args.task == "analyze":
            _handle_analyze(payload)
        elif args.task == "generate":
            _handle_generate(payload)
        elif args.task == "download_model":
            _handle_download_model(payload)
        elif args.task == "import_model":
            _handle_import_model(payload)
        return 0
    except Exception as exc:  # noqa: BLE001
        emit_event("error", message=str(exc), traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
