"""Exportador Standard MIDI File (SMF Type 1) multipista puro en Python.

Exporta pistas separadas listas para arrastrar a Ableton Live, Logic Pro, FL Studio o Cubase:
- Pista 0: Tempo & Meta-información (BPM, compás, título)
- Pista 1: Acordes Invertidos (Rhodes / Piano con voice-leading optimizado)
- Pista 2: Bajo Armónico (Fundamentales + octavas rítmicas)
- Pista 3: Melodía Invertida (Contorno espejado y cuantizado)
- Pista 4: Arpegio / Textura de Pad
- Pista 5: Batería GM (Canal 10)
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Tuple

from inversemusic.core.harmony_engine import TransformedBlueprint

TICKS_PER_BEAT = 480


def _vlq(value: int) -> bytes:
    """Codifica un entero sin signo en Variable-Length Quantity MIDI."""
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _sec_to_ticks(sec: float, bpm: float) -> int:
    beats = sec * (bpm / 60.0)
    return max(0, int(round(beats * TICKS_PER_BEAT)))


def _build_track(events: List[Tuple[int, bytes]], track_name: str = "") -> bytes:
    """Construye un chunk MTrk ordenado por tick absoluto."""
    items: List[Tuple[int, int, bytes]] = []
    if track_name:
        raw_name = track_name.encode("ascii", errors="ignore")
        items.append((0, 0, b"\xFF\x03" + _vlq(len(raw_name)) + raw_name))
    for idx, (tick, payload) in enumerate(events):
        # Note-off antes de note-on en el mismo tick para evitar solapamientos
        priority = 1 if (payload and (payload[0] & 0xF0) == 0x80) else 2
        items.append((max(0, tick), priority, payload))

    items.sort(key=lambda x: (x[0], x[1]))
    body = bytearray()
    prev_tick = 0
    for tick, _, payload in items:
        delta = max(0, tick - prev_tick)
        body.extend(_vlq(delta))
        body.extend(payload)
        prev_tick = tick
    # End of Track
    body.extend(b"\x00\xFF\x2F\x00")
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def _add_note(events: List[Tuple[int, bytes]], channel: int, pitch: int, vel: int, start_tick: int, end_tick: int) -> None:
    p = max(0, min(127, int(pitch)))
    v = max(1, min(127, int(vel)))
    ch = channel & 0x0F
    end_t = max(start_tick + 20, end_tick)
    events.append((start_tick, bytes([0x90 | ch, p, v])))
    events.append((end_t, bytes([0x80 | ch, p, 0])))


def export_blueprint_midi(blueprint: TransformedBlueprint, out_path: str | Path) -> Path:
    """Exporta un TransformedBlueprint como archivo .mid multipista estándar."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bpm = max(40.0, blueprint.target_bpm)
    tempo_us = int(round(60_000_000.0 / bpm))

    # Pista 0: Meta (tempo + compás 4/4)
    meta_events: List[Tuple[int, bytes]] = [
        (0, b"\xFF\x51\x03" + struct.pack(">I", tempo_us)[1:]),
        (0, b"\xFF\x58\x04\x04\x02\x18\x08"),
    ]
    tracks = [_build_track(meta_events, f"InverseMusic - {blueprint.target_key}")]

    # Pista 1: Acordes Invertidos (Electric Piano GM program 4)
    chord_events: List[Tuple[int, bytes]] = [(0, bytes([0xC0, 4]))]
    for chord, voicing in zip(blueprint.inverted_chords, blueprint.voicings):
        t0 = _sec_to_ticks(chord.start_sec, bpm)
        t1 = _sec_to_ticks(chord.end_sec, bpm) - 15
        for idx, note in enumerate(voicing):
            # Ligero arpegiado humano (strum de 10 ticks)
            _add_note(chord_events, 0, note, 84 - idx * 3, t0 + idx * 10, t1)
    tracks.append(_build_track(chord_events, "Inverted Chords (Rhodes)"))

    # Pista 2: Bajo (Synth/Electric Bass GM program 33)
    bass_events: List[Tuple[int, bytes]] = [(0, bytes([0xC1, 33]))]
    for chord in blueprint.inverted_chords:
        root_midi = 36 + (chord.root_pc % 12)
        if root_midi > 45:
            root_midi -= 12
        t0 = _sec_to_ticks(chord.start_sec, bpm)
        t1 = _sec_to_ticks(chord.end_sec, bpm)
        span = max(TICKS_PER_BEAT, t1 - t0)
        # Patrón de bajo con groove sincopado (1, 2.5, 4)
        hits = [
            (0.0, 0.42, 98, root_midi),
            (0.45, 0.72, 82, root_midi),
            (0.75, 0.96, 88, root_midi + 7 if span > TICKS_PER_BEAT * 2 else root_midi),
        ]
        for rel_s, rel_e, vel, pitch in hits:
            s_tick = t0 + int(span * rel_s)
            e_tick = t0 + int(span * rel_e)
            if s_tick < t1:
                _add_note(bass_events, 1, pitch, vel, s_tick, min(t1 - 10, e_tick))
    tracks.append(_build_track(bass_events, "Harmonic Bass"))

    # Pista 3: Melodía Invertida (Lead / Synth Pluck GM program 81)
    mel_events: List[Tuple[int, bytes]] = [(0, bytes([0xC2, 81]))]
    for note in blueprint.inverted_melody:
        t0 = _sec_to_ticks(note.start_sec, bpm)
        t1 = _sec_to_ticks(note.end_sec, bpm)
        _add_note(mel_events, 2, note.midi_pitch, note.velocity, t0, t1)
    tracks.append(_build_track(mel_events, "Inverted Melody"))

    # Pista 4: Arpegio estéreo (Warm Pad / Plucked Harp GM program 89)
    arp_events: List[Tuple[int, bytes]] = [(0, bytes([0xC3, 89]))]
    for chord, voicing in zip(blueprint.inverted_chords, blueprint.voicings):
        t0 = _sec_to_ticks(chord.start_sec, bpm)
        t1 = _sec_to_ticks(chord.end_sec, bpm)
        step = TICKS_PER_BEAT // 2  # corcheas
        idx = 0
        cur = t0
        while cur + step <= t1:
            pitch = voicing[idx % len(voicing)] + 12
            _add_note(arp_events, 3, pitch, 64, cur, cur + step - 20)
            cur += step
            idx += 1
    tracks.append(_build_track(arp_events, "Inverse Arpeggio"))

    # Pista 5: Batería GM (Canal 9 -> 10 en 1-based)
    drum_events: List[Tuple[int, bytes]] = []
    total_ticks = _sec_to_ticks(blueprint.duration_sec, bpm)
    beat = 0
    while beat * TICKS_PER_BEAT < total_ticks:
        t = beat * TICKS_PER_BEAT
        in_bar = beat % 4
        if in_bar in (0, 2):
            _add_note(drum_events, 9, 36, 108, t, t + 120)  # Kick
        if in_bar in (1, 3):
            _add_note(drum_events, 9, 38, 96, t, t + 120)  # Snare
        # Hi-hat en corcheas
        _add_note(drum_events, 9, 42, 74, t, t + 80)
        if t + TICKS_PER_BEAT // 2 < total_ticks:
            _add_note(drum_events, 9, 42, 58, t + TICKS_PER_BEAT // 2, t + TICKS_PER_BEAT // 2 + 80)
        beat += 1
    tracks.append(_build_track(drum_events, "Studio Groove Drums"))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), TICKS_PER_BEAT)
    with open(target, "wb") as f:
        f.write(header)
        for trk in tracks:
            f.write(trk)
    return target
