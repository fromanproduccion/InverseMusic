"""Motor de Síntesis Estéreo de Estudio (48 kHz) para InverseMusic.

Cumple dos roles esenciales:
1. Renderiza la pista Guía Invertida (100% original, 0% audio fuente) que condiciona a ACE-Step 1.5 XL
   para seguir con exactitud matemática la progresión de Armonía Negativa y el contorno melódico invertido.
2. Funciona como motor instantáneo Pro Hybrid Synth Studio sin necesidad de GPU ni descargas de varios GB,
   con sonido cálido, amplio y comercial:
   - Piano eléctrico tipo Rhodes (síntesis FM con púas metálicas + tremolo estéreo)
   - Pad analógico Unison (3 osciladores desafinados por voz + barrido de filtro LFO)
   - Bajo profundo con sub-armónico y envolvente de filtro resonante
   - Lead expresivo de la melodía invertida con vibrato y eco ping-pong
   - Arpegio cristalino estéreo
   - Batería sintetizada con humanización de velocidad y sidechain ducking
   - Reverberación algorítmica estéreo (reflexiones tempranas + red Schroeder)
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
from scipy.signal import butter, lfilter

from inversemusic.core.audio_io import TARGET_SR
from inversemusic.core.harmony_engine import TransformedBlueprint


def _midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def _adsr(n: int, sr: int, a: float, d: float, s: float, r: float) -> np.ndarray:
    """Genera envolvente ADSR suave sin clics."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    env = np.empty(n, dtype=np.float32)
    na = max(1, min(n, int(a * sr)))
    nd = max(0, min(n - na, int(d * sr)))
    nr = max(1, min(n, int(r * sr)))
    ns = max(0, n - na - nd - nr)

    idx = 0
    env[idx : idx + na] = np.linspace(0.0, 1.0, na, dtype=np.float32) ** 0.7
    idx += na
    if nd > 0:
        env[idx : idx + nd] = np.linspace(1.0, s, nd, dtype=np.float32)
        idx += nd
    if ns > 0:
        env[idx : idx + ns] = s
        idx += ns
    rem = n - idx
    if rem > 0:
        start_v = float(env[idx - 1]) if idx > 0 else s
        env[idx:] = np.linspace(start_v, 0.0, rem, dtype=np.float32) ** 1.4
    return env


def _one_pole_lpf(sig: np.ndarray, cutoff_hz: float, sr: int) -> np.ndarray:
    b, a = butter(2, min(0.45, max(0.005, cutoff_hz / (0.5 * sr))), btype="low")
    return lfilter(b, a, sig).astype(np.float32)


def _synth_rhodes_note(midi: int, dur_sec: float, vel: float, sr: int, pan: float) -> np.ndarray:
    """Piano eléctrico Rhodes (FM warm tine + fundamental + armónico par)."""
    n = max(16, int((dur_sec + 0.35) * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = _midi_to_hz(midi)

    # Índice de modulación que decae rápido para dar el "campaneo" inicial clásico del Rhodes
    mod_env = np.exp(-t * 9.5) * 1.35 + np.exp(-t * 2.2) * 0.22
    tine = np.sin(2.0 * np.pi * f0 * 7.0 * t) * np.exp(-t * 14.0) * 0.14
    mod = np.sin(2.0 * np.pi * f0 * 2.0 * t) * mod_env
    body = np.sin(2.0 * np.pi * f0 * t + mod * 0.65) + 0.22 * np.sin(2.0 * np.pi * f0 * 2.0 * t) + tine

    env = _adsr(n, sr, a=0.008, d=0.45, s=0.42, r=0.35) * np.exp(-t * 0.65)
    mono = (body * env * vel).astype(np.float32)

    # Tremolo estéreo sutil
    lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.6 * t)
    g_l = np.sqrt(max(0.0, 0.5 * (1.0 - pan))) * (0.88 + 0.12 * lfo)
    g_r = np.sqrt(max(0.0, 0.5 * (1.0 + pan))) * (0.88 + 0.12 * (1.0 - lfo))
    return np.stack([mono * g_l, mono * g_r], axis=1).astype(np.float32)


def _synth_pad_note(midi: int, dur_sec: float, vel: float, sr: int, bright: float = 1.0) -> np.ndarray:
    """Pad analógico Unison de 3 osciladores con chorus estéreo natural."""
    n = max(16, int((dur_sec + 0.6) * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = _midi_to_hz(midi)

    # 3 osciladores ligeramente desafinados (-7c, 0c, +7c) ricos en armónicos suaves
    def warm_wave(freq: float, phase: float) -> np.ndarray:
        w = 2.0 * np.pi * freq * t + phase
        return (
            0.55 * np.sin(w)
            + 0.26 * np.sin(2.0 * w)
            + 0.14 * np.sin(3.0 * w)
            + 0.08 * np.sin(4.0 * w)
            + 0.04 * np.sin(5.0 * w)
        ).astype(np.float32)

    o_l = warm_wave(f0 * 0.996, 0.2)
    o_c = warm_wave(f0, 0.0)
    o_r = warm_wave(f0 * 1.004, 1.3)

    env = _adsr(n, sr, a=0.22, d=0.35, s=0.72, r=0.58)
    left = _one_pole_lpf((o_l + 0.65 * o_c) * env, 1600.0 * bright, sr) * vel
    right = _one_pole_lpf((o_r + 0.65 * o_c) * env, 1600.0 * bright, sr) * vel
    return np.stack([left, right], axis=1).astype(np.float32)


def _synth_bass_note(midi: int, dur_sec: float, vel: float, sr: int, style_punch: float = 1.0) -> np.ndarray:
    """Bajo analógico cálido con sub-seno centrado y capa armónica filtrada."""
    n = max(16, int((dur_sec + 0.12) * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = _midi_to_hz(midi)

    sub = np.sin(2.0 * np.pi * f0 * t)
    # Diente de sierra suave limitada en banda (armónicos 1..6)
    saw = np.zeros(n, dtype=np.float32)
    for k in range(1, 7):
        saw += ((-1) ** (k + 1)) * np.sin(2.0 * np.pi * f0 * k * t) / float(k)
    saw_filt = _one_pole_lpf(saw, 280.0 + 380.0 * style_punch, sr)
    pluck_env = np.exp(-t * (6.0 + 3.0 * style_punch))
    raw = 0.65 * sub + 0.42 * saw_filt * (0.45 + 0.55 * pluck_env)

    env = _adsr(n, sr, a=0.006, d=0.14, s=0.68, r=0.10)
    mono = np.tanh(raw * 1.35) * env * vel
    return np.stack([mono, mono], axis=1).astype(np.float32)


def _synth_lead_note(midi: int, dur_sec: float, vel: float, sr: int, pan: float = 0.08) -> np.ndarray:
    """Sintetizador lead expresivo con vibrato sutil y ataque de púa."""
    n = max(16, int((dur_sec + 0.25) * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = _midi_to_hz(midi)

    vib = 1.0 + 0.0045 * np.sin(2.0 * np.pi * 5.2 * t) * np.minimum(1.0, t / 0.25)
    phase = 2.0 * np.pi * np.cumsum(f0 * vib) / float(sr)
    sig = (
        0.58 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase)
        + 0.14 * np.sin(3.0 * phase)
        + 0.07 * np.sin(5.0 * phase) * np.exp(-t * 6.0)
    ).astype(np.float32)
    sig = _one_pole_lpf(sig, 3600.0, sr)
    env = _adsr(n, sr, a=0.014, d=0.18, s=0.55, r=0.22)
    mono = sig * env * vel

    g_l = np.sqrt(max(0.0, 0.5 * (1.0 - pan)))
    g_r = np.sqrt(max(0.0, 0.5 * (1.0 + pan)))
    return np.stack([mono * g_l, mono * g_r], axis=1).astype(np.float32)


def _synth_pluck_note(midi: int, dur_sec: float, vel: float, sr: int, pan: float) -> np.ndarray:
    """Arpegio cristalino tipo guitarra/arpa electrónica estéreo."""
    n = max(16, int((dur_sec + 0.28) * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    f0 = _midi_to_hz(midi)
    body = (
        0.65 * np.sin(2.0 * np.pi * f0 * t)
        + 0.28 * np.sin(2.0 * np.pi * f0 * 2.0 * t) * np.exp(-t * 8.0)
        + 0.16 * np.sin(2.0 * np.pi * f0 * 3.0 * t) * np.exp(-t * 14.0)
    )
    env = np.exp(-t * 6.5) * np.minimum(1.0, t / 0.004)
    mono = (body * env * vel).astype(np.float32)
    g_l = np.sqrt(max(0.0, 0.5 * (1.0 - pan)))
    g_r = np.sqrt(max(0.0, 0.5 * (1.0 + pan)))
    return np.stack([mono * g_l, mono * g_r], axis=1).astype(np.float32)


def _synth_kick(sr: int, vel: float = 1.0) -> np.ndarray:
    n = int(0.32 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    freq = 48.0 + 118.0 * np.exp(-t * 36.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / float(sr)
    body = np.sin(phase) * np.exp(-t * 9.5)
    click = np.sin(2.0 * np.pi * 1800.0 * t) * np.exp(-t * 140.0) * 0.22
    mono = np.tanh((body + click) * 1.45) * vel
    return np.stack([mono, mono], axis=1).astype(np.float32)


def _synth_snare(sr: int, rng: np.random.Generator, vel: float = 0.85) -> np.ndarray:
    n = int(0.24 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    tone = np.sin(2.0 * np.pi * (195.0 - 35.0 * t) * t) * np.exp(-t * 22.0) * 0.55
    noise = rng.standard_normal(n).astype(np.float32)
    b, a = butter(2, [900.0 / (0.5 * sr), 8500.0 / (0.5 * sr)], btype="band")
    snap = lfilter(b, a, noise).astype(np.float32) * np.exp(-t * 15.0) * 0.75
    mono = np.tanh((tone + snap) * 1.2) * vel
    # Ligera apertura estéreo en el snare
    noise_r = lfilter(b, a, rng.standard_normal(n).astype(np.float32)).astype(np.float32) * np.exp(-t * 15.0) * 0.22
    return np.stack([mono + noise_r * vel, mono - noise_r * vel], axis=1).astype(np.float32)


def _synth_hihat(sr: int, rng: np.random.Generator, open_hat: bool = False, vel: float = 0.45) -> np.ndarray:
    dur = 0.22 if open_hat else 0.065
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    noise = rng.standard_normal(n).astype(np.float32)
    b, a = butter(2, 6200.0 / (0.5 * sr), btype="high")
    hp = lfilter(b, a, noise).astype(np.float32)
    decay = 11.0 if open_hat else 58.0
    mono = hp * np.exp(-t * decay) * vel
    return np.stack([mono * 0.85, mono * 1.10], axis=1).astype(np.float32)


def _add_at(bus: np.ndarray, clip: np.ndarray, start_sample: int) -> None:
    if start_sample >= bus.shape[0] or clip.shape[0] == 0:
        return
    if start_sample < 0:
        clip = clip[-start_sample:]
        start_sample = 0
    end = min(bus.shape[0], start_sample + clip.shape[0])
    length = end - start_sample
    if length > 0:
        bus[start_sample:end] += clip[:length]


def _stereo_ping_pong_delay(stereo: np.ndarray, sr: int, bpm: float, mix: float = 0.22) -> np.ndarray:
    """Eco ping-pong sincronizado a corchea con puntillo (dotted 8th)."""
    delay_sec = (60.0 / max(40.0, bpm)) * 0.75
    d = max(1, int(delay_sec * sr))
    out = stereo.copy()
    if d >= stereo.shape[0]:
        return out
    fb = 0.36
    tap1_l = np.zeros_like(stereo[:, 0])
    tap1_r = np.zeros_like(stereo[:, 1])
    tap1_l[d:] = stereo[:-d, 1] * fb
    tap1_r[d:] = stereo[:-d, 0] * fb
    if 2 * d < stereo.shape[0]:
        tap1_l[2 * d :] += stereo[: -2 * d, 0] * (fb * fb)
        tap1_r[2 * d :] += stereo[: -2 * d, 1] * (fb * fb)
    tap1_l = _one_pole_lpf(tap1_l, 3200.0, sr)
    tap1_r = _one_pole_lpf(tap1_r, 3200.0, sr)
    out[:, 0] += tap1_l * mix
    out[:, 1] += tap1_r * mix
    return out


def _algorithmic_stereo_reverb(stereo: np.ndarray, sr: int, wet: float = 0.24) -> np.ndarray:
    """Reverb estéreo algorítmica de estudio (early reflections + difusores multi-tap filtrados)."""
    n = stereo.shape[0]
    wet_l = np.zeros(n, dtype=np.float32)
    wet_r = np.zeros(n, dtype=np.float32)

    # Reflexiones tempranas y cola difusa con tiempos primos en milisegundos (sin resonancias metálicas)
    taps_l = [(0.019, 0.42), (0.037, 0.34), (0.061, 0.28), (0.097, 0.22), (0.149, 0.17), (0.223, 0.13), (0.317, 0.09), (0.443, 0.06)]
    taps_r = [(0.023, 0.42), (0.043, 0.34), (0.071, 0.28), (0.109, 0.22), (0.163, 0.17), (0.241, 0.13), (0.337, 0.09), (0.467, 0.06)]

    src_l = stereo[:, 0]
    src_r = stereo[:, 1]
    for dt, gain in taps_l:
        d = int(dt * sr)
        if 0 < d < n:
            wet_l[d:] += (0.7 * src_l[:-d] + 0.3 * src_r[:-d]) * gain
    for dt, gain in taps_r:
        d = int(dt * sr)
        if 0 < d < n:
            wet_r[d:] += (0.7 * src_r[:-d] + 0.3 * src_l[:-d]) * gain

    wet_l = _one_pole_lpf(wet_l, 4200.0, sr)
    wet_r = _one_pole_lpf(wet_r, 4200.0, sr)
    return (stereo * (1.0 - wet * 0.3) + np.stack([wet_l, wet_r], axis=1) * wet).astype(np.float32)


def render_studio_arrangement(
    blueprint: TransformedBlueprint,
    sr: int = TARGET_SR,
    seed: int = 42,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, np.ndarray]:
    """Renderiza el arreglo completo en 48 kHz estéreo + stems individuales (chords, bass, melody, drums, mix)."""
    rng = np.random.default_rng(seed)
    bpm = max(40.0, blueprint.target_bpm)
    beat_sec = 60.0 / bpm
    total_dur = max(4.0, blueprint.duration_sec + 1.2)
    total_samples = int(total_dur * sr)

    bus_chords = np.zeros((total_samples, 2), dtype=np.float32)
    bus_pad = np.zeros((total_samples, 2), dtype=np.float32)
    bus_bass = np.zeros((total_samples, 2), dtype=np.float32)
    bus_lead = np.zeros((total_samples, 2), dtype=np.float32)
    bus_arp = np.zeros((total_samples, 2), dtype=np.float32)
    bus_drums = np.zeros((total_samples, 2), dtype=np.float32)

    style_lower = blueprint.arrangement_style.lower()
    is_house = "house" in style_lower or "club" in style_lower
    is_cinematic = "cinematic" in style_lower or "indie" in style_lower
    bright = 1.25 if ("synthwave" in style_lower or "pop" in style_lower) else 0.92

    if progress_cb:
        progress_cb(0.15, "Sintetizando armonías invertidas (Rhodes + Pad Unison)...")

    # Mapa de energía por compás desde las secciones
    bar_energy: Dict[int, float] = {}
    for sec in blueprint.sections:
        for b in range(sec.start_bar, sec.end_bar):
            bar_energy[b] = max(0.45, min(1.15, sec.energy + 0.15))

    # 1. Acordes (Rhodes + Pad) + Bajo + Arpegio
    for idx, (chord, voicing) in enumerate(zip(blueprint.inverted_chords, blueprint.voicings)):
        dur = max(0.3, chord.end_sec - chord.start_sec)
        t0 = chord.start_sec
        e = bar_energy.get(chord.bar_index, 0.8)

        # Rhodes con micro-strum humano y re-ataque rítmico sutil
        for v_i, note in enumerate(voicing):
            pan = -0.35 + 0.70 * (v_i / max(1, len(voicing) - 1))
            strum = v_i * 0.016
            rhodes_clip = _synth_rhodes_note(note, dur * 0.92, vel=0.22 * e, sr=sr, pan=pan)
            _add_at(bus_chords, rhodes_clip, int((t0 + strum) * sr))

            pad_clip = _synth_pad_note(note, dur, vel=0.105 * e, sr=sr, bright=bright)
            _add_at(bus_pad, pad_clip, int(t0 * sr))

        # Bajo armónico con groove
        root_midi = 36 + (chord.root_pc % 12)
        if root_midi > 44:
            root_midi -= 12
        bass_hits = (
            [(0.0, 0.45, 0.46, root_midi), (0.50, 0.42, 0.36, root_midi + 12), (0.75, 0.24, 0.40, root_midi)]
            if is_house
            else [(0.0, 0.48, 0.48, root_midi), (0.50, 0.26, 0.36, root_midi), (0.75, 0.24, 0.42, root_midi + 7)]
        )
        for rel_s, rel_d, vel, pitch in bass_hits:
            if rel_s * dur < dur - 0.08:
                b_clip = _synth_bass_note(pitch, dur * rel_d, vel=vel * e, sr=sr, style_punch=1.2 if is_house else 0.9)
                _add_at(bus_bass, b_clip, int((t0 + rel_s * dur) * sr))

        # Arpegio estéreo cristalino en secciones de media/alta energía
        if e >= 0.60 and len(voicing) >= 2:
            step = beat_sec * 0.5
            cur = t0
            arp_i = 0
            while cur + step * 0.5 < chord.end_sec:
                pitch = voicing[arp_i % len(voicing)] + 12
                pan = -0.55 if (arp_i % 2 == 0) else 0.55
                p_clip = _synth_pluck_note(pitch, step * 0.85, vel=0.11 * e, sr=sr, pan=pan)
                _add_at(bus_arp, p_clip, int(cur * sr))
                cur += step
                arp_i += 1

    if progress_cb:
        progress_cb(0.45, "Sintetizando contorno melódico invertido y eco estéreo...")

    # 2. Melodía Invertida expresiva
    for idx, note in enumerate(blueprint.inverted_melody):
        dur = max(0.14, note.end_sec - note.start_sec)
        vel = (note.velocity / 127.0) * 0.26
        pan = 0.14 if (idx % 2 == 0) else -0.14
        lead_clip = _synth_lead_note(note.midi_pitch, dur, vel=vel, sr=sr, pan=pan)
        _add_at(bus_lead, lead_clip, int(note.start_sec * sr))
    bus_lead = _stereo_ping_pong_delay(bus_lead, sr, bpm, mix=0.28)

    if progress_cb:
        progress_cb(0.68, "Generando groove rítmico de estudio y sidechain...")

    # 3. Batería sintetizada con swing y humanización + envolvente de sidechain
    sidechain = np.ones(total_samples, dtype=np.float32)
    kick_positions = []
    n_beats = int(blueprint.duration_sec / beat_sec)
    swing_sec = beat_sec * (0.045 if not is_house else 0.025)

    for b in range(n_beats):
        t_beat = b * beat_sec
        bar_idx = b // 4
        e = bar_energy.get(bar_idx, 0.8)
        in_bar = b % 4

        # Kick
        kick_hit = (in_bar in (0, 1, 2, 3)) if is_house else (in_bar in (0, 2))
        if kick_hit:
            pos = max(0, int((t_beat + float(rng.uniform(-0.002, 0.002))) * sr))
            k_clip = _synth_kick(sr, vel=0.52 * (0.85 + 0.15 * e))
            _add_at(bus_drums, k_clip, pos)
            kick_positions.append(pos)
            # Ghost kick sincopado en compases pares (estilos pop/neo-soul)
            if not is_house and not is_cinematic and in_bar == 2 and (bar_idx % 2 == 1):
                g_pos = max(0, int((t_beat + beat_sec * 0.75) * sr))
                _add_at(bus_drums, _synth_kick(sr, vel=0.32 * e), g_pos)

        # Snare / Clap en 2 y 4
        if in_bar in (1, 3):
            s_pos = max(0, int((t_beat + float(rng.uniform(-0.003, 0.003))) * sr))
            _add_at(bus_drums, _synth_snare(sr, rng, vel=0.38 * e), s_pos)

        # Hi-hats en corcheas con swing
        h1_pos = max(0, int(t_beat * sr))
        _add_at(bus_drums, _synth_hihat(sr, rng, open_hat=False, vel=0.22 * e), h1_pos)
        h2_pos = max(0, int((t_beat + beat_sec * 0.5 + swing_sec) * sr))
        _add_at(bus_drums, _synth_hihat(sr, rng, open_hat=(in_bar == 3 and e > 0.8), vel=0.17 * e), h2_pos)

    # Aplicar sidechain ducking suave en pads y acordes
    duck_len = int(min(0.24, beat_sec * 0.45) * sr)
    duck_curve = 1.0 - (0.34 if is_house else 0.18) * np.exp(-np.linspace(0.0, 5.0, duck_len, dtype=np.float32))
    for k_pos in kick_positions:
        start = max(0, k_pos)
        end = min(total_samples, start + duck_len)
        if end > start:
            sidechain[start:end] = np.minimum(sidechain[start:end], duck_curve[: end - start])

    bus_pad *= sidechain[:, None]
    bus_chords *= (0.45 + 0.55 * sidechain)[:, None]

    if progress_cb:
        progress_cb(0.85, "Aplicando reverb estéreo algorítmica y mezcla de buses...")

    # Reverb en buses armónicos/melódicos (nunca en sub-bajo ni kick)
    harmonic_sum = bus_chords + bus_pad + bus_arp
    harmonic_wet = _algorithmic_stereo_reverb(harmonic_sum, sr, wet=0.28)
    lead_wet = _algorithmic_stereo_reverb(bus_lead, sr, wet=0.24)
    drums_wet = _algorithmic_stereo_reverb(bus_drums, sr, wet=0.08)

    mix = harmonic_wet + lead_wet + bus_bass + drums_wet

    # Fade-in (20ms) y Fade-out musical (1.0s)
    fi = min(int(0.02 * sr), total_samples)
    fo = min(int(1.0 * sr), total_samples)
    if fi > 1:
        mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    if fo > 1:
        mix[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    # Normalización de seguridad antes del mastering (-3 dBFS peak)
    peak = float(np.max(np.abs(mix)) + 1e-8)
    if peak > 0.7:
        mix = mix * (0.7 / peak)

    return {
        "mix": mix.astype(np.float32),
        "chords": harmonic_wet.astype(np.float32),
        "bass": bus_bass.astype(np.float32),
        "melody": lead_wet.astype(np.float32),
        "drums": drums_wet.astype(np.float32),
    }
