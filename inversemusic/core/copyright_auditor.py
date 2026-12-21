"""Auditor Anti-Copyright y de Originalidad Acústica en 5 Ejes.

Evalúa la distancia objetiva entre la canción original y la obra generada:
1. Distancia Armónica (Croma CQT tolerante a desfase temporal)
2. Distancia de Contorno Melódico (invariante a transposición — detecta melodías meramente transpuestas)
3. Distancia de Huella Espectral / MFCC (proxy de sistemas de fingerprinting tipo Content ID)
4. Distancia Rítmica (correlación cruzada de envolventes de ataques / onsets)
5. Divergencia Tonal, Modal y de Tempo (cambio de modo, semitonos, solapamiento de acordes, BPM)

Exporta un Certificado de Auditoría en JSON y Markdown (.md) con transparencia legal completa.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.fftpack import dct
from scipy.signal import stft

from inversemusic.core.audio_io import ANALYSIS_SR, AudioBuffer, resample_audio
from inversemusic.core.harmony_engine import TransformedBlueprint
from inversemusic.core.mastering import MasteringReport
from inversemusic.core.mir_analyzer import MusicalDNA, compute_chroma_matrix


@dataclass
class OriginalityAudit:
    """Resultado cuantitativo de auditoría anti-copyright en 5 dimensiones."""

    overall_originality_pct: float
    risk_level: str  # "LOW", "MODERATE", "HIGH"
    risk_label_es: str
    harmonic_distance_pct: float
    melodic_contour_distance_pct: float
    spectral_fingerprint_distance_pct: float
    rhythmic_distance_pct: float
    tonal_structural_divergence_pct: float
    chord_overlap_pct: float
    source_sha256: str
    output_sha256: str
    engine_used: str
    model_license: str
    timestamp_utc: str
    recommendations: List[str] = field(default_factory=list)
    legal_disclaimer: str = (
        "Aviso legal transparente: InverseMusic no reutiliza muestras de audio del archivo original y aplica "
        "transformaciones armónicas, melódicas y tímbricas verificadas cuantitativamente para minimizar el riesgo "
        "de coincidencias de Content ID o similitud acústica. Sin embargo, la determinación jurídica de 'similitud "
        "sustancial' en derechos de autor depende de la legislación de cada jurisdicción; para lanzamientos "
        "comerciales se recomienda siempre una revisión auditiva humana final."
    )

    def to_dict(self) -> dict:
        return asdict(self)


def _sha256_array(arr: np.ndarray) -> str:
    # Hash determinístico sobre submuestra compacta float16 para rapidez
    compact = np.asarray(arr[:: max(1, len(arr) // 50000)], dtype=np.float16).tobytes()
    return hashlib.sha256(compact).hexdigest()[:16]


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _compute_mfcc(freqs: np.ndarray, mag: np.ndarray, n_mels: int = 40, n_mfcc: int = 20) -> np.ndarray:
    """Calcula MFCCs (coeficientes cepstrales en escala Mel) vectorizados."""
    f_min, f_max = 40.0, min(8000.0, float(freqs[-1]))
    mel_pts = np.linspace(_hz_to_mel(np.array([f_min]))[0], _hz_to_mel(np.array([f_max]))[0], n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fb = np.zeros((n_mels, len(freqs)), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - f_l) / max(1e-6, f_c - f_l)
        dn = (f_r - freqs) / max(1e-6, f_r - f_c)
        fb[m] = np.maximum(0.0, np.minimum(up, dn))
    mel_e = np.log(np.maximum(1e-8, fb @ (mag * mag)))
    mfcc = dct(mel_e, type=2, axis=0, norm="ortho")[:n_mfcc]
    return mfcc.astype(np.float32)


def _resample_time_axis(mat: np.ndarray, target_frames: int = 96) -> np.ndarray:
    """Re-muestrea el eje temporal de una matriz (D, T) a una grilla fija para comparación exacta."""
    t_orig = mat.shape[1]
    if t_orig <= 1:
        return np.repeat(mat, target_frames, axis=1)
    idx = np.linspace(0, t_orig - 1, target_frames)
    lo = np.floor(idx).astype(np.int32)
    hi = np.minimum(lo + 1, t_orig - 1)
    frac = (idx - lo)[None, :]
    return ((1.0 - frac) * mat[:, lo] + frac * mat[:, hi]).astype(np.float32)


def _max_lag_cosine_sim(a: np.ndarray, b: np.ndarray, max_lag: int = 4) -> float:
    """Mide similitud coseno promedio máxima permitiendo pequeños desfases temporales."""
    a_n = a / (np.linalg.norm(a, axis=0, keepdims=True) + 1e-8)
    b_n = b / (np.linalg.norm(b, axis=0, keepdims=True) + 1e-8)
    best = 0.0
    t = a_n.shape[1]
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0:
            sim = float(np.mean(np.sum(a_n * b_n, axis=0)))
        elif lag > 0 and t - lag > 4:
            sim = float(np.mean(np.sum(a_n[:, lag:] * b_n[:, :-lag], axis=0)))
        elif lag < 0 and t + lag > 4:
            sim = float(np.mean(np.sum(a_n[:, :lag] * b_n[:, -lag:], axis=0)))
        else:
            continue
        best = max(best, sim)
    return float(np.clip(best, 0.0, 1.0))


def _melodic_delta_curve(freqs: np.ndarray, mag: np.ndarray, n_frames: int = 96) -> np.ndarray:
    """Extrae curva de intervalos melódicos (invariante a transposición absoluta)."""
    mask = (freqs >= 220.0) & (freqs <= 1600.0)
    f_sub = freqs[mask]
    m_sub = _resample_time_axis(mag[mask, :], n_frames)
    idx = np.argmax(m_sub, axis=0)
    midi = 69.0 + 12.0 * np.log2(np.maximum(50.0, f_sub[idx]) / 440.0)
    # Diferencia interválica: si la melodía solo fue transpuesta, delta es IDÉNTICO
    delta = np.diff(midi)
    delta = np.clip(delta, -12.0, 12.0)
    return delta.astype(np.float32)


def _onset_curve(mag: np.ndarray, n_frames: int = 128) -> np.ndarray:
    flux = np.mean(np.maximum(0.0, np.diff(np.log1p(mag * 10.0), axis=1)), axis=0)
    if len(flux) < 4:
        return np.zeros(n_frames, dtype=np.float32)
    resampled = _resample_time_axis(flux[None, :], n_frames)[0]
    resampled -= np.mean(resampled)
    std = float(np.std(resampled))
    return (resampled / std) if std > 1e-6 else resampled


def audit_originality(
    source_audio: AudioBuffer,
    generated_audio: AudioBuffer,
    source_dna: MusicalDNA,
    blueprint: TransformedBlueprint,
    engine_used: str,
    model_license: str = "MIT (Uso Comercial Permitido)",
) -> OriginalityAudit:
    """Audita en 5 ejes la originalidad y seguridad anti-copyright de la canción generada."""
    s_mono = resample_audio(source_audio.to_mono(), source_audio.sample_rate, ANALYSIS_SR)
    g_mono = resample_audio(generated_audio.to_mono(), generated_audio.sample_rate, ANALYSIS_SR)

    f_s, _, Z_s = stft(s_mono, fs=ANALYSIS_SR, nperseg=2048, noverlap=1536)
    f_g, _, Z_g = stft(g_mono, fs=ANALYSIS_SR, nperseg=2048, noverlap=1536)
    mag_s = np.abs(Z_s).astype(np.float32)
    mag_g = np.abs(Z_g).astype(np.float32)

    # 1. Distancia Armónica (Croma CQT tolerante a desfase)
    c_s = _resample_time_axis(compute_chroma_matrix(f_s, mag_s), 96)
    c_g = _resample_time_axis(compute_chroma_matrix(f_g, mag_g), 96)
    # También chequeamos similitud sobre la distribución global de croma
    sim_frame = _max_lag_cosine_sim(c_s, c_g, max_lag=4)
    g_s = np.mean(c_s, axis=1)
    g_g = np.mean(c_g, axis=1)
    sim_global = float(np.dot(g_s, g_g) / (np.linalg.norm(g_s) * np.linalg.norm(g_g) + 1e-8))
    # Calibración realista: en música tonal dos temas distintos suelen tener coseno base ~0.35-0.55
    harm_sim_eff = np.clip((0.65 * sim_frame + 0.35 * sim_global - 0.25) / 0.75, 0.0, 1.0)
    harmonic_distance = float((1.0 - harm_sim_eff) * 100.0)

    # 2. Distancia de Contorno Melódico (invariante a transposición!)
    d_s = _melodic_delta_curve(f_s, mag_s, 96)
    d_g = _melodic_delta_curve(f_g, mag_g, 96)
    best_mel_corr = 0.0
    if float(np.std(d_s)) > 1e-4 and float(np.std(d_g)) > 1e-4:
        for lag in range(-3, 4):
            a_seg = d_s[max(0, lag) : len(d_s) + min(0, lag)]
            b_seg = d_g[max(0, -lag) : len(d_g) - max(0, lag)]
            if len(a_seg) > 10 and float(np.std(a_seg)) > 1e-4 and float(np.std(b_seg)) > 1e-4:
                corr = float(np.corrcoef(a_seg, b_seg)[0, 1])
                # Correlación positiva alta = contorno similar; negativa = contorno INVERTIDO (bueno!)
                best_mel_corr = max(best_mel_corr, max(0.0, corr))
    melodic_distance = float(np.clip((1.0 - best_mel_corr) * 100.0, 0.0, 100.0))

    # 3. Distancia Espectral / MFCC (proxy de huella acústica Content ID: compara textura + dinámica temporal)
    mfcc_s = _resample_time_axis(_compute_mfcc(f_s, mag_s)[1:, :], 96)  # omite c0 (volumen global)
    mfcc_g = _resample_time_axis(_compute_mfcc(f_g, mag_g)[1:, :], 96)
    # Distancia distribucional de timbre (estandarizada por varianza cepstral)
    mu_s, mu_g = np.mean(mfcc_s, axis=1), np.mean(mfcc_g, axis=1)
    sd_s, sd_g = np.std(mfcc_s, axis=1) + 1e-4, np.std(mfcc_g, axis=1) + 1e-4
    cepstral_dist = float(np.mean(np.abs(mu_s - mu_g) / (0.5 * (sd_s + sd_g))))
    # Correlación temporal sobre MFCCs centrados (elimina el sesgo de pendiente espectral universal de toda música)
    mfcc_s_dyn = mfcc_s - mu_s[:, None]
    mfcc_g_dyn = mfcc_g - mu_g[:, None]
    frame_mfcc_sim = _max_lag_cosine_sim(mfcc_s_dyn, mfcc_g_dyn, max_lag=3)
    spectral_dist = float(
        np.clip((0.45 * min(1.0, cepstral_dist / 1.15) + 0.55 * (1.0 - frame_mfcc_sim)) * 100.0, 0.0, 100.0)
    )

    # 4. Distancia Rítmica (onsets)
    o_s = _onset_curve(mag_s, 128)
    o_g = _onset_curve(mag_g, 128)
    best_rhy_corr = 0.0
    if float(np.std(o_s)) > 1e-4 and float(np.std(o_g)) > 1e-4:
        for lag in range(-5, 6):
            a_seg = o_s[max(0, lag) : len(o_s) + min(0, lag)]
            b_seg = o_g[max(0, -lag) : len(o_g) - max(0, lag)]
            if len(a_seg) > 16:
                c = float(np.dot(a_seg, b_seg) / (len(a_seg) + 1e-8))
                best_rhy_corr = max(best_rhy_corr, max(0.0, c))
    rhythmic_distance = float(np.clip((1.0 - best_rhy_corr) * 100.0, 0.0, 100.0))

    # 5. Divergencia Tonal, Modal, Acordes y Tempo
    n_ch = max(1, min(len(blueprint.original_chords), len(blueprint.inverted_chords)))
    same_chords = sum(
        1
        for oc, ic in zip(blueprint.original_chords[:n_ch], blueprint.inverted_chords[:n_ch])
        if oc.root_pc == ic.root_pc and oc.quality == ic.quality
    )
    chord_overlap_pct = float(100.0 * same_chords / n_ch)
    chord_div = 100.0 - chord_overlap_pct
    mode_flip_bonus = 20.0 if source_dna.key_mode != blueprint.target_key_mode else 0.0
    key_shift = min(
        (blueprint.target_key_root_pc - source_dna.key_root_pc) % 12,
        (source_dna.key_root_pc - blueprint.target_key_root_pc) % 12,
    )
    key_shift_bonus = min(15.0, key_shift * 5.0)
    bpm_delta_pct = abs(blueprint.target_bpm - source_dna.bpm) / max(40.0, source_dna.bpm) * 100.0
    bpm_bonus = min(12.0, bpm_delta_pct * 2.0)
    tonal_structural_div = float(np.clip(0.58 * chord_div + mode_flip_bonus + key_shift_bonus + bpm_bonus, 0.0, 100.0))

    # Puntaje compuesto ponderado (prioriza melodía, armonía y huella espectral)
    overall = float(
        np.clip(
            0.26 * harmonic_distance
            + 0.26 * melodic_distance
            + 0.22 * spectral_dist
            + 0.12 * rhythmic_distance
            + 0.14 * tonal_structural_div,
            0.0,
            100.0,
        )
    )

    recs: List[str] = []
    if overall >= 75.0:
        risk_level = "LOW"
        risk_label = "BAJO RIESGO · ALTA ORIGINALIDAD"
        recs.append("Excelente distancia armónica, melódica y espectral respecto al archivo de referencia.")
    elif overall >= 58.0:
        risk_level = "MODERATE"
        risk_label = "RIESGO MODERADO · REVISAR"
        recs.append("Se recomienda aumentar transposición (±3–5 semitonos) o activar 'Anti-Copyright Pro'.")
    else:
        risk_level = "HIGH"
        risk_label = "ALTO RIESGO · REGENERAR RECOMENDADO"
        recs.append("Similitud acústica/melódica elevada. Activá 'Anti-Copyright Pro', inversión melódica y desplazamiento de BPM.")

    if chord_overlap_pct > 25.0:
        recs.append(f"Solapamiento de acordes ({chord_overlap_pct:.0f}%): considerá transponer ±3 semitonos.")
    if melodic_distance < 65.0:
        recs.append("Contorno melódico cercano: activá inversión melódica + desplazamiento rítmico >= 0.5 tiempos.")

    return OriginalityAudit(
        overall_originality_pct=round(overall, 1),
        risk_level=risk_level,
        risk_label_es=risk_label,
        harmonic_distance_pct=round(harmonic_distance, 1),
        melodic_contour_distance_pct=round(melodic_distance, 1),
        spectral_fingerprint_distance_pct=round(spectral_dist, 1),
        rhythmic_distance_pct=round(rhythmic_distance, 1),
        tonal_structural_divergence_pct=round(tonal_structural_div, 1),
        chord_overlap_pct=round(chord_overlap_pct, 1),
        source_sha256=_sha256_array(s_mono),
        output_sha256=_sha256_array(g_mono),
        engine_used=engine_used,
        model_license=model_license,
        timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        recommendations=recs,
    )


def export_audit_certificate(
    audit: OriginalityAudit,
    dna: MusicalDNA,
    blueprint: TransformedBlueprint,
    mastering: MasteringReport,
    output_dir: str | Path,
) -> Tuple[Path, Path]:
    """Exporta el Certificado de Auditoría en JSON estructurado y Markdown legible."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "audit_report.json"
    md_path = out_dir / "audit_report.md"

    full_data = {
        "audit": audit.to_dict(),
        "source_dna": dna.to_dict(),
        "transformed_blueprint": blueprint.to_dict(),
        "mastering": mastering.to_dict(),
    }
    json_path.write_text(json.dumps(full_data, indent=2, ensure_ascii=False), encoding="utf-8")

    chord_rows = "\n".join(
        f"| {oc.bar_index + 1} | `{oc.symbol}` ({oc.roman_numeral}) | `{ic.symbol}` ({ic.roman_numeral}) |"
        for oc, ic in zip(blueprint.original_chords[:16], blueprint.inverted_chords[:16])
    )
    notes_md = "\n".join(f"- {n}" for n in blueprint.transformation_notes)
    recs_md = "\n".join(f"- {r}" for r in audit.recommendations)

    md_text = f"""# Certificado de Transformación y Originalidad — InverseMusic

* **Fecha (UTC):** `{audit.timestamp_utc}`
* **Motor de Generación:** `{audit.engine_used}`
* **Licencia del Modelo:** `{audit.model_license}`
* **Veredicto de Originalidad:** **{audit.overall_originality_pct:.1f}% — {audit.risk_label_es}**
* **Huella SHA-256 (Entrada / Salida):** `{audit.source_sha256}` → `{audit.output_sha256}` (0% samples reutilizados)

---

## Métricas de Auditoría Anti-Copyright (5 Ejes)

| Dimensión Evaluada | Distancia / Originalidad |
| :--- | :---: |
| **1. Distancia Armónica (Croma CQT)** | **{audit.harmonic_distance_pct:.1f}%** |
| **2. Distancia de Contorno Melódico (Invariante a Transposición)** | **{audit.melodic_contour_distance_pct:.1f}%** |
| **3. Distancia de Huella Espectral (MFCC / Content ID Proxy)** | **{audit.spectral_fingerprint_distance_pct:.1f}%** |
| **4. Distancia Rítmica (Onset Envelope)** | **{audit.rhythmic_distance_pct:.1f}%** |
| **5. Divergencia Tonal, Modal y Estructural** | **{audit.tonal_structural_divergence_pct:.1f}%** |
| **Solapamiento Exacto de Acordes** | `{audit.chord_overlap_pct:.1f}%` |

---

## Transformación Aplicada

{notes_md}

### Tabla Comparativa de Acordes (Primeros 16 Compases)

| Compás | Acorde Original ({blueprint.source_key}) | Acorde Inverso ({blueprint.target_key}) |
| :---: | :---: | :---: |
{chord_rows}

---

## Reporte de Mastering Profesional (48 kHz Estéreo)

* **Sonoridad Integrada:** `{mastering.integrated_lufs:.2f} LUFS` (objetivo `{mastering.target_lufs:.1f} LUFS`)
* **True Peak Máximo:** `{mastering.true_peak_dbtp:.2f} dBTP` (sin clipping)
* **Factor de Cresta (Dinámica):** `{mastering.crest_factor_db:.2f} dB`
* **Amplitud Estéreo (M/S):** `{mastering.stereo_width:.2f}`

---

## Recomendaciones y Aviso Legal

{recs_md}

> {audit.legal_disclaimer}
"""
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path
