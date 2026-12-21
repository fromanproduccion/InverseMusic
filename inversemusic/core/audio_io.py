"""Carga, remuestreo, normalización y guardado resiliente de audio multi-formato (WAV, FLAC, OGG, MP3, M4A)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 48000
ANALYSIS_SR = 22050
SUPPORTED_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".opus", ".aiff", ".aif")


@dataclass
class AudioBuffer:
    """Buffer de audio en coma flotante float32 con forma (samples, channels)."""

    samples: np.ndarray  # shape: (N, 2) float32 in [-1.0, 1.0]
    sample_rate: int
    source_path: str = ""

    @property
    def duration(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(self.samples.shape[0]) / float(self.sample_rate)

    @property
    def channels(self) -> int:
        return 1 if self.samples.ndim == 1 else int(self.samples.shape[1])

    def to_mono(self) -> np.ndarray:
        if self.samples.ndim == 1:
            return self.samples.astype(np.float32, copy=False)
        return np.mean(self.samples, axis=1, dtype=np.float32)

    def to_stereo(self) -> np.ndarray:
        if self.samples.ndim == 1:
            return np.stack([self.samples, self.samples], axis=1).astype(np.float32)
        if self.samples.shape[1] == 1:
            return np.repeat(self.samples, 2, axis=1).astype(np.float32)
        return self.samples[:, :2].astype(np.float32, copy=False)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Remuestrea audio 1D o 2D (N, C) usando filtro polifásico de alta calidad."""
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    from math import gcd

    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    if audio.ndim == 1:
        out = resample_poly(audio.astype(np.float64), up, down)
        return out.astype(np.float32)
    channels = [resample_poly(audio[:, c].astype(np.float64), up, down) for c in range(audio.shape[1])]
    return np.stack(channels, axis=1).astype(np.float32)


def _ensure_stereo_float32(data: np.ndarray) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    elif arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.shape[1] > 2:
        arr = arr[:, :2]
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return arr


def _load_with_soundfile(path: Path) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return _ensure_stereo_float32(data), int(sr)


def _load_with_pyav(path: Path) -> Tuple[np.ndarray, int]:
    import av  # type: ignore

    container = av.open(str(path))
    stream = next((s for s in container.streams if s.type == "audio"), None)
    if stream is None:
        raise ValueError(f"No se encontró pista de audio en {path.name}")
    sr = int(stream.rate or TARGET_SR)
    frames = []
    for frame in container.decode(stream):
        arr = frame.to_ndarray()
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            arr = arr.T
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
        else:
            arr = arr.astype(np.float32)
        frames.append(arr)
    container.close()
    if not frames:
        raise ValueError(f"Archivo de audio vacío: {path.name}")
    data = np.concatenate(frames, axis=0)
    return _ensure_stereo_float32(data), sr


def _load_with_ffmpeg(path: Path, target_sr: int) -> Tuple[np.ndarray, int]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg no está disponible en PATH")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(path),
            "-ac",
            "2",
            "-ar",
            str(target_sr),
            "-c:a",
            "pcm_f32le",
            str(tmp_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return _load_with_soundfile(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _load_pure_wav(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
        data = ints.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Profundidad de bits WAV no soportada: {sampwidth * 8}-bit")
    data = data.reshape(-1, n_channels)
    return _ensure_stereo_float32(data), int(sr)


def load_audio(path: str | Path, target_sr: int | None = TARGET_SR) -> AudioBuffer:
    """Carga cualquier archivo de audio con 4 niveles de fallback seguros."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"No existe el archivo de audio: {file_path}")

    errors: list[str] = []
    data: np.ndarray | None = None
    sr: int = TARGET_SR

    for loader_name, fn in (
        ("soundfile", lambda: _load_with_soundfile(file_path)),
        ("pyav", lambda: _load_with_pyav(file_path)),
        ("ffmpeg", lambda: _load_with_ffmpeg(file_path, target_sr or TARGET_SR)),
        ("pure_wav", lambda: _load_pure_wav(file_path)),
    ):
        try:
            data, sr = fn()
            break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{loader_name}: {exc}")

    if data is None:
        detail = " | ".join(errors)
        raise RuntimeError(
            f"No se pudo decodificar '{file_path.name}'. Instalá `av` o `ffmpeg` para MP3/M4A. Detalle: {detail}"
        )

    if target_sr is not None and sr != target_sr:
        data = resample_audio(data, sr, target_sr)
        sr = target_sr

    return AudioBuffer(samples=_ensure_stereo_float32(data), sample_rate=sr, source_path=str(file_path))


def save_audio(
    path: str | Path,
    samples: np.ndarray,
    sample_rate: int = TARGET_SR,
    subtype: str = "PCM_24",
) -> Path:
    """Guarda audio estéreo en WAV (24-bit por defecto) o FLAC con prevención de clipping."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stereo = _ensure_stereo_float32(samples)
    stereo = np.clip(stereo, -1.0, 1.0)

    ext = out_path.suffix.lower()
    try:
        import soundfile as sf

        if ext == ".flac":
            sf.write(str(out_path), stereo, sample_rate, subtype="PCM_24", format="FLAC")
        elif ext == ".ogg":
            sf.write(str(out_path), stereo, sample_rate, format="OGG")
        else:
            sf.write(str(out_path), stereo, sample_rate, subtype=subtype, format="WAV")
        return out_path
    except Exception:
        # Fallback WAV 16-bit puro si soundfile falla
        pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm.tobytes())
        return out_path


def compute_waveform_peaks(samples: np.ndarray, num_bins: int = 1200) -> np.ndarray:
    """Calcula envolvente de picos normalizada [0, 1] para renderizado rápido en la UI."""
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    n = len(mono)
    if n == 0 or num_bins <= 0:
        return np.zeros(max(1, num_bins), dtype=np.float32)
    if n <= num_bins:
        peaks = np.abs(mono).astype(np.float32)
        return np.pad(peaks, (0, num_bins - n))
    stride = n // num_bins
    trimmed = mono[: stride * num_bins].reshape(num_bins, stride)
    peaks = np.max(np.abs(trimmed), axis=1).astype(np.float32)
    peak_max = float(np.max(peaks))
    if peak_max > 1e-8:
        peaks /= peak_max
    return peaks
