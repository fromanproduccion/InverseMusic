"""Extractor MIR (Music Information Retrieval) de ADN musical completo.

Extrae sin depender de modelos propietarios:
- Separación armónico-percusiva (HPSS por mediana espectral 2D)
- Tempo (BPM) con normalización de octava y grilla de pulsos
- Tonalidad y modo (Krumhansl-Schmuckler sobre croma filtrada)
- Progresión de acordes sincronizada al compás con suavizado de Viterbi
- Contorno melódico dominante (estimación f0 armónica por compás/subdivisión)
- Segmentación estructural (Intro / Verse / Pre-Chorus / Chorus / Bridge / Outro)
- Perfil tímbrico, dinámico y descriptores estilísticos para ACE-Step 1.5
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import stft

from inversemusic.core.audio_io import ANALYSIS_SR, AudioBuffer, resample_audio

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Perfiles Krumhansl-Schmuckler (1990) calibrados para música popular y cinematográfica
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

# Plantillas de acordes (intervalos en semitonos desde la fundamental + pesos armónicos)
CHORD_TEMPLATES_SPEC: Dict[str, Tuple[Tuple[int, float], ...]] = {
    "maj": ((0, 1.00), (4, 0.85), (7, 0.90)),
    "min": ((0, 1.00), (3, 0.85), (7, 0.90)),
    "maj7": ((0, 1.00), (4, 0.82), (7, 0.86), (11, 0.62)),
    "min7": ((0, 1.00), (3, 0.82), (7, 0.86), (10, 0.62)),
    "7": ((0, 1.00), (4, 0.82), (7, 0.84), (10, 0.68)),
    "dim": ((0, 1.00), (3, 0.85), (6, 0.85)),
    "sus4": ((0, 1.00), (5, 0.82), (7, 0.90)),
    "sus2": ((0, 1.00), (2, 0.82), (7, 0.90)),
}

QUALITY_SUFFIX = {
    "maj": "",
    "min": "m",
    "maj7": "maj7",
    "min7": "m7",
    "7": "7",
    "dim": "dim",
    "sus4": "sus4",
    "sus2": "sus2",
    "aug": "aug",
    "m7b5": "m7b5",
    "min6": "m6",
    "maj6": "6",
}


@dataclass
class ChordEvent:
    """Acorde detectado o transformado en una ventana temporal."""

    start_sec: float
    end_sec: float
    bar_index: int
    root_pc: int  # 0..11
    quality: str  # maj, min, maj7, min7, 7, dim, sus4, sus2, aug, m7b5, min6, maj6
    confidence: float = 1.0
    pitch_classes: List[int] = field(default_factory=list)
    roman_numeral: str = ""

    @property
    def symbol(self) -> str:
        name = NOTE_NAMES_SHARP[self.root_pc % 12]
        return f"{name}{QUALITY_SUFFIX.get(self.quality, self.quality)}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["symbol"] = self.symbol
        return d


@dataclass
class SectionEvent:
    """Sección estructural detectada de la canción."""

    label: str  # Intro, Verse, Pre-Chorus, Chorus, Bridge, Outro
    start_sec: float
    end_sec: float
    start_bar: int
    end_bar: int
    energy: float  # 0..1


@dataclass
class MelodyNote:
    """Nota de contorno melódico cuantizada en pulso."""

    start_sec: float
    end_sec: float
    midi_pitch: int  # 0 si silencio
    velocity: int  # 1..127


@dataclass
class MusicalDNA:
    """Resumen simbólico y acústico completo de la canción cargada."""

    source_path: str
    duration_sec: float
    sample_rate: int
    bpm: float
    time_signature: str
    key_root_pc: int
    key_mode: str  # "major" o "minor"
    key_confidence: float
    chords: List[ChordEvent]
    melody: List[MelodyNote]
    sections: List[SectionEvent]
    brightness_hz: float
    percussive_ratio: float
    stereo_width: float
    dynamic_range_db: float
    rms_energy: float
    style_tags: List[str]
    mood_descriptor: str
    chroma_summary: List[float]  # 12 valores normalizados

    @property
    def key_name(self) -> str:
        mode_label = "Major" if self.key_mode == "major" else "Minor"
        return f"{NOTE_NAMES_SHARP[self.key_root_pc % 12]} {mode_label}"

    def to_dict(self) -> dict:
        return {
            "source_path": self.source_path,
            "duration_sec": round(self.duration_sec, 3),
            "sample_rate": self.sample_rate,
            "bpm": round(self.bpm, 2),
            "time_signature": self.time_signature,
            "key_root_pc": self.key_root_pc,
            "key_mode": self.key_mode,
            "key_name": self.key_name,
            "key_confidence": round(self.key_confidence, 4),
            "chords": [c.to_dict() for c in self.chords],
            "melody": [asdict(m) for m in self.melody],
            "sections": [asdict(s) for s in self.sections],
            "brightness_hz": round(self.brightness_hz, 1),
            "percussive_ratio": round(self.percussive_ratio, 3),
            "stereo_width": round(self.stereo_width, 3),
            "dynamic_range_db": round(self.dynamic_range_db, 2),
            "rms_energy": round(self.rms_energy, 4),
            "style_tags": list(self.style_tags),
            "mood_descriptor": self.mood_descriptor,
            "chroma_summary": [round(float(x), 4) for x in self.chroma_summary],
        }


def _compute_stft_mag(mono: np.ndarray, sr: int, n_fft: int = 4096, hop: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, Zxx = stft(mono, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, padded=True)
    mag = np.abs(Zxx).astype(np.float32)
    return freqs, times, mag


def _hpss_mask(mag: np.ndarray, kernel_h: int = 17, kernel_p: int = 17) -> Tuple[np.ndarray, np.ndarray]:
    """Separación armónico-percusiva (Fitzgerald 2010) mediante filtros de mediana 2D."""
    h_filt = median_filter(mag, size=(1, kernel_h))
    p_filt = median_filter(mag, size=(kernel_p, 1))
    eps = 1e-8
    h_pow = h_filt * h_filt
    p_pow = p_filt * p_filt
    denom = h_pow + p_pow + eps
    harm = mag * (h_pow / denom)
    perc = mag * (p_pow / denom)
    return harm, perc


def compute_chroma_matrix(freqs: np.ndarray, harm_mag: np.ndarray) -> np.ndarray:
    """Proyecta el espectro armónico (55 Hz - 4200 Hz) en 12 clases de altura normalizadas."""
    n_frames = harm_mag.shape[1]
    chroma = np.zeros((12, n_frames), dtype=np.float32)
    valid = (freqs >= 55.0) & (freqs <= 4200.0)
    f_val = freqs[valid]
    m_val = harm_mag[valid, :] ** 2  # energía

    # Mapeo logarítmico a MIDI con ponderación suave por cercanía al semitono exacto
    midi = 69.0 + 12.0 * np.log2(f_val / 440.0)
    nearest = np.round(midi)
    dist = np.abs(midi - nearest)
    weight = np.exp(-0.5 * (dist / 0.35) ** 2).astype(np.float32)
    # Ponderación por registro (resalta graves/medios armónicos 100-1800 Hz)
    reg_w = np.exp(-0.5 * ((np.log2(f_val / 350.0)) / 1.8) ** 2).astype(np.float32)
    total_w = (weight * reg_w)[:, None]

    pcs = np.mod(nearest.astype(np.int32), 12)
    weighted_energy = m_val * total_w
    for pc in range(12):
        idx = pcs == pc
        if np.any(idx):
            chroma[pc] = np.sum(weighted_energy[idx], axis=0)

    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    chroma = chroma / norms
    return chroma


def _estimate_bpm(perc_mag: np.ndarray, sr: int, hop: int) -> float:
    """Estima BPM usando envolvente de flujo espectral + autocorrelación con prior musical."""
    diff = np.maximum(0.0, np.diff(np.log1p(perc_mag * 10.0), axis=1))
    onset = np.mean(diff, axis=0)
    if len(onset) < 16 or float(np.std(onset)) < 1e-6:
        return 116.0

    onset = onset - np.mean(onset)
    fps = sr / float(hop)

    # Autocorrelación vía FFT
    n_fft = 1 << int(np.ceil(np.log2(len(onset) * 2)))
    spec = np.fft.rfft(onset, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: len(onset)]
    if ac[0] > 0:
        ac = ac / ac[0]

    min_bpm, max_bpm = 65.0, 175.0
    min_lag = max(1, int(round(fps * 60.0 / max_bpm)))
    max_lag = min(len(ac) - 1, int(round(fps * 60.0 / min_bpm)))
    if max_lag <= min_lag:
        return 116.0

    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 * fps / lags
    # Prior gaussiano suave centrado en 118 BPM (evita errores de doble/mitad)
    prior = np.exp(-0.5 * ((np.log2(bpms / 118.0)) / 0.55) ** 2)
    scores = ac[lags] * prior
    # Refuerzo armónico de pulso (2x lag = doble tiempo / compás)
    for idx, lag in enumerate(lags):
        if lag * 2 < len(ac):
            scores[idx] += 0.35 * ac[lag * 2] * prior[idx]

    best_idx = int(np.argmax(scores))
    bpm = float(bpms[best_idx])
    while bpm < 72.0:
        bpm *= 2.0
    while bpm > 168.0:
        bpm /= 2.0
    return round(bpm, 1)


def _estimate_key(chroma: np.ndarray) -> Tuple[int, str, float]:
    """Estimación Krumhansl-Schmuckler sobre la croma global ponderada."""
    profile = np.mean(chroma, axis=1).astype(np.float64)
    if float(np.std(profile)) < 1e-7:
        return 0, "major", 0.5

    best_score = -2.0
    second_score = -2.0
    best_root = 0
    best_mode = "major"

    for root in range(12):
        for mode, tmpl in (("major", KS_MAJOR), ("minor", KS_MINOR)):
            shifted = np.roll(tmpl, root)
            corr = float(np.corrcoef(profile, shifted)[0, 1])
            if corr > best_score:
                second_score = best_score
                best_score = corr
                best_root = root
                best_mode = mode
            elif corr > second_score:
                second_score = corr

    confidence = float(np.clip(0.5 + 0.5 * best_score + 0.4 * max(0.0, best_score - second_score), 0.1, 0.99))
    return best_root, best_mode, confidence


def _build_chord_vocab() -> Tuple[List[Tuple[int, str]], np.ndarray]:
    labels: List[Tuple[int, str]] = []
    templates: List[np.ndarray] = []
    for root in range(12):
        for qual, intervals in CHORD_TEMPLATES_SPEC.items():
            vec = np.zeros(12, dtype=np.float32)
            for iv, w in intervals:
                vec[(root + iv) % 12] = w
            vec /= np.linalg.norm(vec) + 1e-8
            labels.append((root, qual))
            templates.append(vec)
    return labels, np.stack(templates, axis=0)


_CHORD_LABELS, _CHORD_TEMPLATES = _build_chord_vocab()


def _detect_chords_viterbi(
    chroma: np.ndarray,
    times: np.ndarray,
    duration: float,
    bpm: float,
    key_root: int,
    key_mode: str,
) -> List[ChordEvent]:
    """Detecta acordes por compás (4 tiempos) con decodificación de Viterbi y prior diatónico."""
    beat_sec = 60.0 / max(40.0, bpm)
    bar_sec = beat_sec * 4.0
    # Usa ventanas de 1 compás (o medio compás si la canción es muy corta)
    step_sec = bar_sec if duration >= 12.0 else max(beat_sec * 2.0, 1.0)
    n_bars = max(1, int(np.ceil(duration / step_sec)))

    # Escala diatónica para prior musical suave (evita falsos cromatismos por ruido)
    scale_intervals = (0, 2, 4, 5, 7, 9, 11) if key_mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    scale_pcs = {(key_root + iv) % 12 for iv in scale_intervals}

    n_states = len(_CHORD_LABELS)
    diatonic_prior = np.zeros(n_states, dtype=np.float32)
    for idx, (root, qual) in enumerate(_CHORD_LABELS):
        ivs = [iv for iv, _ in CHORD_TEMPLATES_SPEC[qual]]
        chord_pcs = {(root + iv) % 12 for iv in ivs}
        in_scale_ratio = len(chord_pcs & scale_pcs) / float(len(chord_pcs))
        # Favorece tríadas y séptimas limpias sobre acordes exóticos cuando el ajuste es similar
        simplicity = 0.04 if qual in ("maj", "min") else (0.015 if qual in ("min7", "maj7", "7") else -0.02)
        diatonic_prior[idx] = 0.14 * in_scale_ratio + simplicity

    obs = np.zeros((n_bars, n_states), dtype=np.float32)
    bar_bounds: List[Tuple[float, float]] = []

    for b in range(n_bars):
        t0 = b * step_sec
        t1 = min(duration, (b + 1) * step_sec)
        bar_bounds.append((t0, t1))
        mask = (times >= t0) & (times < t1)
        if np.any(mask):
            c_bar = np.mean(chroma[:, mask], axis=1)
        else:
            nearest = int(np.clip(np.searchsorted(times, t0), 0, chroma.shape[1] - 1))
            c_bar = chroma[:, nearest]
        norm = float(np.linalg.norm(c_bar))
        if norm > 1e-8:
            c_bar = c_bar / norm
        scores = _CHORD_TEMPLATES @ c_bar + diatonic_prior
        obs[b] = scores

    # Viterbi con penalización moderada de cambio (evita parpadeos, permite progresiones reales)
    stay_bonus = 0.04
    dp = np.zeros((n_bars, n_states), dtype=np.float32)
    back = np.zeros((n_bars, n_states), dtype=np.int32)
    dp[0] = obs[0]

    for b in range(1, n_bars):
        prev = dp[b - 1]
        best_prev_idx = int(np.argmax(prev))
        best_prev_val = float(prev[best_prev_idx])
        for s in range(n_states):
            stay_val = float(prev[s]) + stay_bonus
            if stay_val >= best_prev_val:
                dp[b, s] = stay_val + obs[b, s]
                back[b, s] = s
            else:
                dp[b, s] = best_prev_val + obs[b, s]
                back[b, s] = best_prev_idx

    path = [0] * n_bars
    path[-1] = int(np.argmax(dp[-1]))
    for b in range(n_bars - 2, -1, -1):
        path[b] = int(back[b + 1, path[b + 1]])

    events: List[ChordEvent] = []
    for b, state_idx in enumerate(path):
        root, qual = _CHORD_LABELS[state_idx]
        t0, t1 = bar_bounds[b]
        ivs = [iv for iv, _ in CHORD_TEMPLATES_SPEC[qual]]
        pcs = sorted({(root + iv) % 12 for iv in ivs})
        raw_sim = float(np.clip(obs[b, state_idx] - diatonic_prior[state_idx], 0.0, 1.0))
        events.append(
            ChordEvent(
                start_sec=round(t0, 3),
                end_sec=round(t1, 3),
                bar_index=b,
                root_pc=root,
                quality=qual,
                confidence=round(raw_sim, 3),
                pitch_classes=pcs,
            )
        )
    return events


def _extract_melody_contour(
    freqs: np.ndarray,
    times: np.ndarray,
    harm_mag: np.ndarray,
    duration: float,
    bpm: float,
) -> List[MelodyNote]:
    """Extrae el contorno melódico dominante en el registro vocal/lead (220 Hz - 1400 Hz)."""
    beat_sec = 60.0 / max(40.0, bpm)
    step_sec = beat_sec * 0.5  # corcheas
    n_steps = max(1, int(np.ceil(duration / step_sec)))

    lead_mask = (freqs >= 220.0) & (freqs <= 1400.0)
    f_lead = freqs[lead_mask]
    m_lead = harm_mag[lead_mask, :]
    global_thresh = float(np.percentile(m_lead, 70)) if m_lead.size > 0 else 0.0

    notes: List[MelodyNote] = []
    for i in range(n_steps):
        t0 = i * step_sec
        t1 = min(duration, (i + 1) * step_sec)
        tmask = (times >= t0) & (times < t1)
        if not np.any(tmask) or len(f_lead) == 0:
            continue
        spec = np.mean(m_lead[:, tmask], axis=1)
        peak_idx = int(np.argmax(spec))
        peak_val = float(spec[peak_idx])
        if peak_val < global_thresh * 0.55:
            continue
        freq_hz = float(f_lead[peak_idx])
        midi_pitch = int(np.clip(round(69.0 + 12.0 * np.log2(freq_hz / 440.0)), 55, 86))
        vel = int(np.clip(62 + 50 * (peak_val / (float(np.max(m_lead)) + 1e-8)), 55, 118))

        # Fusiona notas consecutivas idénticas para un fraseo natural
        if notes and notes[-1].midi_pitch == midi_pitch and abs(notes[-1].end_sec - t0) < 0.05 and (t1 - notes[-1].start_sec) <= beat_sec * 2.0:
            notes[-1].end_sec = round(t1, 3)
        else:
            notes.append(MelodyNote(start_sec=round(t0, 3), end_sec=round(t1, 3), midi_pitch=midi_pitch, velocity=vel))
    return notes


def _segment_sections(
    mono: np.ndarray,
    sr: int,
    chords: List[ChordEvent],
    duration: float,
) -> List[SectionEvent]:
    """Segmenta la estructura de la canción por energía y cambios de fraseo en bloques musicales."""
    n_bars = len(chords)
    if n_bars <= 4:
        return [
            SectionEvent(
                label="Main Theme",
                start_sec=0.0,
                end_sec=round(duration, 3),
                start_bar=0,
                end_bar=n_bars,
                energy=0.75,
            )
        ]

    bar_energies = []
    for c in chords:
        i0 = int(c.start_sec * sr)
        i1 = max(i0 + 1, min(len(mono), int(c.end_sec * sr)))
        seg = mono[i0:i1]
        bar_energies.append(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
    max_e = max(bar_energies) + 1e-8
    norm_e = [e / max_e for e in bar_energies]

    block_size = 4 if n_bars >= 8 else 2
    sections: List[SectionEvent] = []
    n_blocks = int(np.ceil(n_bars / float(block_size)))
    block_energies = [
        float(np.mean(norm_e[i * block_size : min(n_bars, (i + 1) * block_size)]))
        for i in range(n_blocks)
    ]
    med_e = float(np.median(block_energies))

    for idx in range(n_blocks):
        b0 = idx * block_size
        b1 = min(n_bars, (idx + 1) * block_size)
        e = block_energies[idx]
        if idx == 0 and e < med_e * 0.92:
            label = "Intro"
        elif idx == n_blocks - 1 and e < med_e * 0.92:
            label = "Outro"
        elif e >= med_e * 1.06:
            label = "Chorus"
        elif idx == n_blocks - 2 and n_blocks >= 5:
            label = "Bridge"
        else:
            label = "Verse"
        sections.append(
            SectionEvent(
                label=label,
                start_sec=chords[b0].start_sec,
                end_sec=chords[b1 - 1].end_sec,
                start_bar=b0,
                end_bar=b1,
                energy=round(e, 3),
            )
        )
    return sections


def _infer_style_and_mood(
    bpm: float,
    key_mode: str,
    brightness_hz: float,
    percussive_ratio: float,
    dynamic_range_db: float,
) -> Tuple[List[str], str]:
    """Genera etiquetas estilísticas y descriptores de producción para guiar a ACE-Step 1.5."""
    tags: List[str] = []
    if bpm >= 122:
        tags.append("electronic dance" if percussive_ratio > 0.38 else "upbeat pop")
    elif bpm >= 102:
        tags.append("modern indie pop" if brightness_hz > 1700 else "groove R&B")
    elif bpm >= 84:
        tags.append("cinematic lo-fi" if brightness_hz < 1500 else "mid-tempo alternative")
    else:
        tags.append("ambient cinematic" if percussive_ratio < 0.25 else "downtempo neo-soul")

    if brightness_hz > 2200:
        tags.append("crisp bright mix")
    elif brightness_hz < 1200:
        tags.append("warm analog tone")
    else:
        tags.append("balanced studio mix")

    if percussive_ratio > 0.42:
        tags.append("punchy drums")
    elif percussive_ratio < 0.20:
        tags.append("lush atmospheric pads")
    else:
        tags.append("tight rhythmic groove")

    if dynamic_range_db > 11.0:
        tags.append("expressive dynamics")
    else:
        tags.append("radio-ready polish")

    if key_mode == "major":
        mood = "uplifting, luminous, melodic" if bpm >= 105 else "warm, nostalgic, heartfelt"
    else:
        mood = "driving, hypnotic, moody" if bpm >= 112 else "introspective, emotional, cinematic"

    return tags, mood


def analyze_audio(audio: AudioBuffer) -> MusicalDNA:
    """Ejecuta el análisis MIR completo sobre un AudioBuffer."""
    stereo = audio.to_stereo()
    mono_full = audio.to_mono()

    # Métricas estéreo y dinámicas a frecuencia nativa
    mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side = 0.5 * (stereo[:, 0] - stereo[:, 1])
    rms_mid = float(np.sqrt(np.mean(mid * mid) + 1e-12))
    rms_side = float(np.sqrt(np.mean(side * side) + 1e-12))
    stereo_width = float(np.clip(rms_side / (rms_mid + 1e-8), 0.0, 1.5))

    rms_energy = float(np.sqrt(np.mean(mono_full * mono_full) + 1e-12))
    peak = float(np.max(np.abs(mono_full)) + 1e-12)
    dynamic_range_db = float(20.0 * np.log10(peak / rms_energy))

    # Remuestreo a 22.05 kHz para análisis MIR veloz y preciso
    mono = resample_audio(mono_full, audio.sample_rate, ANALYSIS_SR)
    freqs, times, mag = _compute_stft_mag(mono, ANALYSIS_SR, n_fft=4096, hop=512)
    harm_mag, perc_mag = _hpss_mask(mag, kernel_h=17, kernel_p=17)

    harm_e = float(np.sum(harm_mag * harm_mag))
    perc_e = float(np.sum(perc_mag * perc_mag))
    percussive_ratio = perc_e / (harm_e + perc_e + 1e-8)

    spec_sum = np.sum(mag, axis=0) + 1e-8
    centroid = np.sum(freqs[:, None] * mag, axis=0) / spec_sum
    brightness_hz = float(np.median(centroid))

    chroma = compute_chroma_matrix(freqs, harm_mag)
    bpm = _estimate_bpm(perc_mag, ANALYSIS_SR, hop=512)
    key_root, key_mode, key_conf = _estimate_key(chroma)
    chords = _detect_chords_viterbi(chroma, times, audio.duration, bpm, key_root, key_mode)
    melody = _extract_melody_contour(freqs, times, harm_mag, audio.duration, bpm)
    sections = _segment_sections(mono, ANALYSIS_SR, chords, audio.duration)
    style_tags, mood = _infer_style_and_mood(bpm, key_mode, brightness_hz, percussive_ratio, dynamic_range_db)

    chroma_summary = np.mean(chroma, axis=1)
    c_norm = float(np.linalg.norm(chroma_summary))
    if c_norm > 1e-8:
        chroma_summary = chroma_summary / c_norm

    return MusicalDNA(
        source_path=audio.source_path,
        duration_sec=audio.duration,
        sample_rate=audio.sample_rate,
        bpm=bpm,
        time_signature="4/4",
        key_root_pc=key_root,
        key_mode=key_mode,
        key_confidence=key_conf,
        chords=chords,
        melody=melody,
        sections=sections,
        brightness_hz=brightness_hz,
        percussive_ratio=percussive_ratio,
        stereo_width=stereo_width,
        dynamic_range_db=dynamic_range_db,
        rms_energy=rms_energy,
        style_tags=style_tags,
        mood_descriptor=mood,
        chroma_summary=[float(x) for x in chroma_summary],
    )
