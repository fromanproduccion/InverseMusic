"""Backend de generación neural con ACE-Step 1.5 / 1.5 XL (4B DiT, Licencia MIT Comercial).

Por qué ACE-Step 1.5 es la elección #1 Open-Source en 2026 para uso comercial sin conflictos:
- Licencia MIT en código y pesos (a diferencia de YuE2 y HeartMuLa que usan CC BY-NC 4.0 no comercial).
- Salida nativa estéreo de 48 kHz (10s a 10 min) con arquitectura híbrida Qwen3 LM + Diffusion Transformer (DiT).
- Soporte multiplataforma real: NVIDIA CUDA, Apple Silicon MPS y CPU (<4 GB VRAM en Turbo 2B; 8-12 GB en XL 4B).
- Control de `bpm`, `keyscale`, `timesignature`, `duration`, `caption`, `lyrics` y `audio_cover_strength`.

Cortafuegos Anti-Copyright de InverseMusic:
- NUNCA se pasa la canción original del usuario como `src_audio`.
- En modo `inverted_guide`: se pasa nuestra pista guía 100% recién sintetizada con Armonía Negativa
  y contorno melódico invertido, con `audio_cover_strength` acotado a [0.25, 0.65].
- En modo `pure_blueprint`: `text2music` puro desde el blueprint armónico invertido (0% audio de entrada).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from inversemusic.core.audio_io import TARGET_SR, load_audio, save_audio
from inversemusic.core.device import DeviceProfile, detect_device_profile
from inversemusic.core.harmony_engine import TransformedBlueprint


@dataclass
class ModelSpec:
    """Especificación de un modelo soportado en InverseMusic."""

    id: str
    name: str
    hf_repo: str
    license_name: str
    commercial_safe: bool
    vram_min_gb: float
    disk_size_gb: float
    sample_rate: int
    description: str
    local_dir_name: str

    def to_dict(self) -> dict:
        return asdict(self)


MODEL_CATALOG: List[ModelSpec] = [
    ModelSpec(
        id="acestep-v15-xl-turbo",
        name="ACE-Step 1.5 XL Turbo (4B DiT)",
        hf_repo="ACE-Music/acestep-v15-xl-turbo-diffusers",
        license_name="MIT (Uso Comercial Permitido)",
        commercial_safe=True,
        vram_min_gb=10.0,
        disk_size_gb=8.5,
        sample_rate=48000,
        description="Máxima fidelidad profesional open-source 2026 (4B DiT, 48 kHz estéreo, generación ultrarrápida en 8 pasos).",
        local_dir_name="acestep-v15-xl-turbo",
    ),
    ModelSpec(
        id="acestep-v15-turbo",
        name="ACE-Step 1.5 Turbo (2B DiT · Low VRAM)",
        hf_repo="ACE-Music/Ace-Step1.5",
        license_name="MIT (Uso Comercial Permitido)",
        commercial_safe=True,
        vram_min_gb=4.0,
        disk_size_gb=4.8,
        sample_rate=48000,
        description="Excelente calidad comercial con <4 GB VRAM en CUDA y fluido en Apple Silicon M1/M2/M3/M4 (16 GB RAM).",
        local_dir_name="acestep-v15-turbo",
    ),
    ModelSpec(
        id="studio-hybrid-synth",
        name="InverseMusic Studio Hybrid Synth (Instantáneo · Sin GPU)",
        hf_repo="builtin://studio-hybrid-synth",
        license_name="MIT (Integrado · 100% Local)",
        commercial_safe=True,
        vram_min_gb=0.0,
        disk_size_gb=0.0,
        sample_rate=48000,
        description="Motor polifónico de estudio 48 kHz (Rhodes FM, Pad Unison, Bajo, Lead, Batería, Reverb + Mastering -14 LUFS). Funciona al instante en cualquier Mac o Windows.",
        local_dir_name="",
    ),
]


def get_app_models_dir() -> Path:
    """Carpeta `models/` junto al ejecutable del programa (Windows .exe / macOS .app) o raíz del repo."""
    from inversemusic.core.runtime_python import get_app_base_dir

    return get_app_base_dir() / "models"


def get_model_search_dirs() -> List[Path]:
    """Rutas donde InverseMusic busca pesos descargados, en orden de prioridad."""
    dirs: List[Path] = []
    env_dir = os.environ.get("INVERSEMUSIC_MODELS_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.append(get_app_models_dir())
    dirs.append(Path.home() / ".inversemusic" / "models")
    # Deduplicar preservando orden
    unique: List[Path] = []
    seen = set()
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def get_models_root() -> Path:
    """Carpeta principal donde se guardan/importan modelos (prioriza `models/` junto al programa si ya existe)."""
    app_models = get_app_models_dir()
    env_dir = os.environ.get("INVERSEMUSIC_MODELS_DIR")
    if env_dir:
        root = Path(env_dir)
    elif app_models.exists():
        root = app_models
    else:
        root = Path.home() / ".inversemusic" / "models"
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_model_spec(model_id: str) -> ModelSpec:
    for spec in MODEL_CATALOG:
        if spec.id == model_id:
            return spec
    return MODEL_CATALOG[-1]


def _dir_has_model_weights(target: Path) -> bool:
    if not target.exists() or not target.is_dir():
        return False
    return (
        any(target.rglob("*.safetensors"))
        or any(target.rglob("model_index.json"))
        or any(target.rglob("*.bin"))
    )


def find_installed_model_dir(model_id: str) -> Optional[Path]:
    """Busca la carpeta instalada de un modelo en `<programa>/models/` o `~/.inversemusic/models/`."""
    spec = get_model_spec(model_id)
    if spec.id == "studio-hybrid-synth":
        return get_models_root()
    for base in get_model_search_dirs():
        candidate = base / spec.local_dir_name
        if _dir_has_model_weights(candidate):
            return candidate
        # También acepta si pusieron el nombre de repo Hugging Face directamente
        alt = base / spec.hf_repo.split("/")[-1]
        if _dir_has_model_weights(alt):
            return alt
    return None


def is_model_installed(model_id: str) -> bool:
    if model_id == "studio-hybrid-synth":
        return True
    return find_installed_model_dir(model_id) is not None


def import_model_folder(
    model_id: str,
    source_folder: str | Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Importa una carpeta de modelo descargada manualmente a la carpeta de modelos del programa."""
    import shutil

    spec = get_model_spec(model_id)
    src = Path(source_folder)
    if not _dir_has_model_weights(src):
        raise ValueError(
            f"La carpeta '{src}' no contiene archivos de modelo válidos (.safetensors, .bin o model_index.json)."
        )
    env_dir = os.environ.get("INVERSEMUSIC_MODELS_DIR")
    dest_root = Path(env_dir) if env_dir else get_app_models_dir()
    # Si se puede escribir junto al programa, usamos `<programa>/models/`; si no (ej. /Applications sin permisos), `~/.inversemusic/models/`
    try:
        dest_root.mkdir(parents=True, exist_ok=True)
        test_probe = dest_root / ".write_test"
        test_probe.write_text("ok", encoding="utf-8")
        test_probe.unlink(missing_ok=True)
    except Exception:
        dest_root = Path.home() / ".inversemusic" / "models"
        dest_root.mkdir(parents=True, exist_ok=True)

    dest = dest_root / spec.local_dir_name
    if src.resolve() == dest.resolve():
        return dest

    if progress_cb:
        progress_cb(0.2, f"Copiando {spec.name} a {dest}...")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)
    if progress_cb:
        progress_cb(1.0, f"{spec.name} importado correctamente en {dest}")
    return dest


def download_model(
    model_id: str,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    """Descarga el checkpoint MIT oficial de ACE-Step 1.5 desde Hugging Face."""
    spec = get_model_spec(model_id)
    if spec.id == "studio-hybrid-synth":
        return get_models_root()

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Para descargar ACE-Step 1.5 instalá las dependencias de IA: pip install -e '.[ai]'"
        ) from exc

    import threading

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    dest = get_models_root() / spec.local_dir_name
    dest.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(0.05, f"Descargando {spec.name} ({spec.hf_repo}) — Licencia {spec.license_name}...")

    stop_evt = threading.Event()

    def _monitor_bytes() -> None:
        expected_bytes = max(1.0, spec.disk_size_gb * (1024**3))
        while not stop_evt.wait(1.5):
            try:
                total = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
                frac = min(0.95, 0.05 + 0.90 * (total / expected_bytes))
                gb = total / (1024**3)
                if progress_cb:
                    progress_cb(frac, f"Descargando {spec.name}: {gb:.2f} / {spec.disk_size_gb:.1f} GB...")
            except Exception:
                pass

    mon = threading.Thread(target=_monitor_bytes, daemon=True)
    mon.start()
    try:
        local_path = snapshot_download(
            repo_id=spec.hf_repo,
            local_dir=str(dest),
        )
    finally:
        stop_evt.set()
        mon.join(timeout=1.0)

    if progress_cb:
        progress_cb(1.0, f"{spec.name} listo en {local_path}")
    return Path(local_path)


@dataclass
class GenerationRequest:
    """Parámetros de generación neural segura en ACE-Step 1.5."""

    model_id: str = "auto"  # auto, acestep-v15-xl-turbo, acestep-v15-turbo, studio-hybrid-synth
    conditioning_mode: str = "inverted_guide"  # "inverted_guide" | "pure_blueprint"
    guide_strength: float = 0.48  # estrictamente acotado [0.25, 0.65] sobre nuestra guía invertida
    inference_steps: int = 8  # 8 pasos en Turbo; 32-50 en SFT/Base
    guidance_scale: float = 7.0
    seed: int = 42
    remote_api_url: str = ""  # Opcional: servidor ACE-Step 1.5 local o remoto (ej. http://127.0.0.1:8001)
    custom_prompt_override: str = ""


def _generate_via_remote_api(
    api_url: str,
    blueprint: TransformedBlueprint,
    req: GenerationRequest,
    guide_wav_path: Optional[Path],
    out_wav_path: Path,
) -> Tuple[np.ndarray, int, str]:
    """Conecta con una instancia local/remota de servidor ACE-Step 1.5 REST API."""
    endpoint = api_url.rstrip("/") + "/release_task"
    payload: Dict[str, object] = {
        "prompt": req.custom_prompt_override.strip() or blueprint.ace_step_prompt,
        "lyrics": blueprint.ace_step_lyrics_structure,
        "bpm": int(round(blueprint.target_bpm)),
        "keyscale": blueprint.target_key,
        "timesignature": blueprint.time_signature,
        "audio_duration": float(blueprint.duration_sec),
        "inference_steps": int(req.inference_steps),
        "guidance_scale": float(req.guidance_scale),
        "seed": int(req.seed),
        "task_type": "cover" if (req.conditioning_mode == "inverted_guide" and guide_wav_path) else "text2music",
    }
    if req.conditioning_mode == "inverted_guide" and guide_wav_path:
        payload["src_audio_path"] = str(guide_wav_path)
        payload["audio_cover_strength"] = float(np.clip(req.guide_strength, 0.25, 0.65))

    data = json.dumps(payload).encode("utf-8")
    http_req = urllib.request.Request(endpoint, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(http_req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"No se pudo conectar al servidor ACE-Step 1.5 en {api_url}: {exc}") from exc

    audio_path = body.get("audio_path") or body.get("output_path")
    if audio_path and Path(audio_path).exists():
        buf = load_audio(audio_path, target_sr=TARGET_SR)
        save_audio(out_wav_path, buf.samples, TARGET_SR)
        return buf.samples, TARGET_SR, f"ACE-Step 1.5 Remote API ({api_url})"
    raise RuntimeError(f"Respuesta inesperada del servidor ACE-Step 1.5: {body}")


def _generate_via_native_acestep(
    spec: ModelSpec,
    device: DeviceProfile,
    blueprint: TransformedBlueprint,
    req: GenerationRequest,
    guide_wav_path: Optional[Path],
    out_wav_path: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[np.ndarray, int, str]:
    """Ejecuta el paquete oficial `acestep` (ACE-Step 1.5 AceStepHandler + generate_music)."""
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    if progress_cb:
        progress_cb(0.20, f"Cargando {spec.name} en {device.backend.upper()}...")

    model_dir = find_installed_model_dir(spec.id) or (get_models_root() / spec.local_dir_name)
    dit = AceStepHandler()
    dit.initialize_service(
        project_root=str(model_dir),
        config_path=spec.local_dir_name,
        device=device.backend,
        use_flash_attention=False,
        compile_model=False,
    )

    use_cover = req.conditioning_mode == "inverted_guide" and guide_wav_path is not None
    strength = float(np.clip(req.guide_strength, 0.25, 0.65))
    params = GenerationParams(
        task_type="cover" if use_cover else "text2music",
        caption=req.custom_prompt_override.strip() or blueprint.ace_step_prompt,
        lyrics=blueprint.ace_step_lyrics_structure,
        bpm=int(round(blueprint.target_bpm)),
        keyscale=blueprint.target_key,
        timesignature=blueprint.time_signature,
        duration=float(blueprint.duration_sec),
        src_audio=str(guide_wav_path) if use_cover else None,
        audio_cover_strength=strength if use_cover else 0.0,
        inference_steps=int(req.inference_steps),
        guidance_scale=float(req.guidance_scale),
        seed=int(req.seed),
    )
    cfg = GenerationConfig(batch_size=1, audio_format="wav")

    if progress_cb:
        progress_cb(0.55, f"Generando música original con {spec.name} (Licencia MIT)...")

    result = generate_music(dit, None, params, cfg, save_dir=str(out_wav_path.parent))
    if not result.audios:
        raise RuntimeError("ACE-Step 1.5 no devolvió archivos de audio.")
    generated_path = Path(result.audios[0]["path"])
    buf = load_audio(generated_path, target_sr=TARGET_SR)
    save_audio(out_wav_path, buf.samples, TARGET_SR)
    return buf.samples, TARGET_SR, f"{spec.name} (Native ACE-Step · {device.backend.upper()})"


def _generate_via_diffusers(
    spec: ModelSpec,
    device: DeviceProfile,
    blueprint: TransformedBlueprint,
    req: GenerationRequest,
    guide_wav_path: Optional[Path],
    out_wav_path: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[np.ndarray, int, str]:
    """Ejecuta ACE-Step 1.5 mediante Hugging Face `diffusers.AceStepPipeline`."""
    import torch  # type: ignore
    from diffusers import AceStepPipeline  # type: ignore

    installed_dir = find_installed_model_dir(spec.id)
    source = str(installed_dir) if installed_dir is not None else spec.hf_repo

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(device.recommended_dtype, torch.float32)

    if progress_cb:
        progress_cb(0.20, f"Cargando AceStepPipeline ({spec.name}) en {device.backend.upper()}...")

    pipe = AceStepPipeline.from_pretrained(source, torch_dtype=dtype)
    if device.use_cpu_offload and device.backend == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device.backend)

    generator = torch.Generator(device="cpu").manual_seed(int(req.seed))
    kwargs: Dict[str, object] = {
        "prompt": req.custom_prompt_override.strip() or blueprint.ace_step_prompt,
        "lyrics": blueprint.ace_step_lyrics_structure,
        "audio_duration": float(blueprint.duration_sec),
        "bpm": int(round(blueprint.target_bpm)),
        "keyscale": blueprint.target_key,
        "timesignature": blueprint.time_signature,
        "num_inference_steps": int(req.inference_steps),
        "guidance_scale": float(req.guidance_scale),
        "generator": generator,
    }
    if req.conditioning_mode == "inverted_guide" and guide_wav_path is not None:
        kwargs["src_audio_path"] = str(guide_wav_path)
        kwargs["audio_cover_strength"] = float(np.clip(req.guide_strength, 0.25, 0.65))

    if progress_cb:
        progress_cb(0.55, f"Sintetizando audio 48 kHz con {spec.name} (Diffusers)...")

    out = pipe(**kwargs)
    audio_tensor = out.audios[0]
    arr = audio_tensor.detach().cpu().float().numpy()
    if arr.ndim == 2 and arr.shape[0] <= 2 and arr.shape[0] < arr.shape[1]:
        arr = arr.T
    save_audio(out_wav_path, arr, TARGET_SR)

    # Limpieza de memoria GPU/MPS
    if device.backend == "cuda":
        torch.cuda.empty_cache()
    elif device.backend == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()

    return arr.astype(np.float32), TARGET_SR, f"{spec.name} (Diffusers · {device.backend.upper()})"


def generate_neural_or_hybrid_audio(
    blueprint: TransformedBlueprint,
    guide_audio: np.ndarray,
    guide_wav_path: Path,
    out_wav_path: Path,
    req: GenerationRequest,
    device: Optional[DeviceProfile] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[np.ndarray, int, str, List[str]]:
    """Orquesta la generación usando ACE-Step 1.5 XL / Turbo si está listo, con fallback limpio al Studio Hybrid Synth."""
    dev = device or detect_device_profile()
    notes: List[str] = []

    # 1. Servidor remoto/local ACE-Step 1.5 explícito
    if req.remote_api_url.strip():
        try:
            if progress_cb:
                progress_cb(0.25, f"Conectando con servidor ACE-Step 1.5 ({req.remote_api_url})...")
            audio, sr, engine_label = _generate_via_remote_api(
                req.remote_api_url.strip(),
                blueprint,
                req,
                guide_wav_path,
                out_wav_path,
            )
            return audio, sr, engine_label, notes
        except Exception as exc:  # noqa: BLE001
            notes.append(f"Servidor ACE-Step no disponible ({exc}); continuando con motor local.")

    selected_id = dev.recommended_model_id if req.model_id == "auto" else req.model_id
    spec = get_model_spec(selected_id)

    # 2. Intentar ACE-Step 1.5 local si el usuario eligió un checkpoint neural y está instalado/disponible
    if spec.id != "studio-hybrid-synth":
        if dev.acestep_available and is_model_installed(spec.id):
            try:
                audio, sr, label = _generate_via_native_acestep(
                    spec, dev, blueprint, req, guide_wav_path, out_wav_path, progress_cb
                )
                return audio, sr, label, notes
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Fallback desde ACE-Step nativo ({exc}).")

        if dev.diffusers_available and dev.torch_available and is_model_installed(spec.id):
            try:
                audio, sr, label = _generate_via_diffusers(
                    spec, dev, blueprint, req, guide_wav_path, out_wav_path, progress_cb
                )
                return audio, sr, label, notes
            except Exception as exc:  # noqa: BLE001
                notes.append(f"Fallback desde Diffusers AceStepPipeline ({exc}).")

        if not is_model_installed(spec.id):
            notes.append(
                f"Los pesos locales de {spec.name} no están descargados aún. "
                f"Se usó el Motor Studio Hybrid Synth 48 kHz (podés descargar ACE-Step 1.5 en 'Modelos IA' con 1 clic)."
            )

    # 3. Motor Pro Hybrid Synth Studio (instantáneo, 100% local, 48 kHz estéreo, 0% samples originales)
    if progress_cb:
        progress_cb(0.75, "Finalizando render con InverseMusic Studio Hybrid Synth (48 kHz)...")
    save_audio(out_wav_path, guide_audio, TARGET_SR)
    return guide_audio, TARGET_SR, "InverseMusic Studio Hybrid Synth (48 kHz · MIT)", notes
