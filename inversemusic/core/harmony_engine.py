"""Motor de Armonía Inversa y Transformación Musical Anti-Copyright.

Implementa transformaciones de teoría musical rigurosas y auditivamente profesionales:
1. negative_harmony  — Armonía Negativa de Ernst Levy / Jacob Collier: reflexión exacta sobre el eje Tónica–Quinta
   p' = (2*T + 7 - p) mod 12. Preserva la gravedad funcional mientras invierte polaridad e intervalos.
2. modal_mirror      — Intercambio modal paralelo (Mayor <-> menor) + espejado de grados diatónicos.
3. neo_riemannian    — Transformaciones Neo-Riemannianas (PLR) + sustituciones tritonales jazz/cinemáticas.
4. chromatic_mediant — Giros de mediante cromática con conducción de voces suave (estilo moderno/cinematográfico).
5. anti_match_pro    — Máxima distancia anti-copyright: Armonía Negativa + Inversión de Contorno Melódico +
   Desplazamiento Rítmico + Transposición Tonal + Shift de BPM + Re-orquestación tímbrica.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from inversemusic.core.mir_analyzer import (
    NOTE_NAMES_SHARP,
    QUALITY_SUFFIX,
    ChordEvent,
    MelodyNote,
    MusicalDNA,
    SectionEvent,
)

# Vocabulario extendido para identificar acordes resultantes de reflexiones armónicas exactas
IDENTIFY_CHORD_SPECS: List[Tuple[str, Tuple[int, ...]]] = [
    ("maj", (0, 4, 7)),
    ("min", (0, 3, 7)),
    ("maj7", (0, 4, 7, 11)),
    ("min7", (0, 3, 7, 10)),
    ("7", (0, 4, 7, 10)),
    ("min6", (0, 3, 7, 9)),
    ("maj6", (0, 4, 7, 9)),
    ("m7b5", (0, 3, 6, 10)),
    ("dim", (0, 3, 6)),
    ("aug", (0, 4, 8)),
    ("sus4", (0, 5, 7)),
    ("sus2", (0, 2, 7)),
]

STRATEGY_METADATA: Dict[str, Dict[str, str]] = {
    "negative_harmony": {
        "name": "Armonía Negativa (Levy / Collier)",
        "short": "Reflexión exacta sobre el eje Tónica–Quinta (V7 → iv6, Mayor ↔ menor).",
        "copyright_strength": "Alta",
    },
    "anti_match_pro": {
        "name": "Anti-Copyright Pro (Inversión Total)",
        "short": "Armonía Negativa + Melodía Invertida + Shift BPM/Tonalidad + Re-orquestación.",
        "copyright_strength": "Máxima",
    },
    "modal_mirror": {
        "name": "Espejo Modal Paralelo",
        "short": "Invierte la polaridad modal (Mayor ↔ menor) y refleja los grados diatónicos.",
        "copyright_strength": "Alta",
    },
    "neo_riemannian": {
        "name": "Neo-Riemanniana (PLR + Tritono)",
        "short": "Sustituciones tritonales y giros PLR con conducción de voces jazz/cinemática.",
        "copyright_strength": "Alta",
    },
    "chromatic_mediant": {
        "name": "Mediantes Cromáticas Cinemáticas",
        "short": "Re-armonización épica por terceras cromáticas manteniendo la emoción original.",
        "copyright_strength": "Muy Alta",
    },
}


@dataclass
class TransformConfig:
    """Configuración completa de transformación armónica y estructural."""

    strategy: str = "anti_match_pro"
    transpose_semitones: int = 3  # 0 = mantiene centro tonal; ±2..5 maximiza distancia anti-match
    bpm_shift_percent: float = 5.5  # cambio de tempo sutil pero efectivo para anti-fingerprint
    invert_melody: bool = True
    rhythmic_displacement_beats: float = 0.5  # desplaza el ataque melódico medio tiempo
    reorchestrate_style: str = "auto"  # auto, synthwave, neo_soul, cinematic_pop, deep_house, acoustic_indie
    voice_leading: bool = True
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HarmonicAxisMap:
    """Mapa de reflexión de los 12 semitonos para visualizar en la rueda armónica."""

    tonic_pc: int
    dominant_pc: int
    axis_label: str
    pairs: List[Tuple[int, int]]  # 6 pares reflejados (a, b)
    mapping: Dict[int, int]


@dataclass
class TransformedBlueprint:
    """Partitura simbólica y blueprint completo de la nueva canción original."""

    strategy: str
    strategy_name: str
    source_key: str
    target_key: str
    target_key_root_pc: int
    target_key_mode: str
    source_bpm: float
    target_bpm: float
    duration_sec: float
    time_signature: str
    axis_map: HarmonicAxisMap
    original_chords: List[ChordEvent]
    inverted_chords: List[ChordEvent]
    voicings: List[List[int]]  # notas MIDI exactas por acorde con voice-leading optimizado
    inverted_melody: List[MelodyNote]
    sections: List[SectionEvent]
    arrangement_style: str
    ace_step_prompt: str
    ace_step_lyrics_structure: str
    transformation_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "strategy_name": self.strategy_name,
            "source_key": self.source_key,
            "target_key": self.target_key,
            "target_key_root_pc": self.target_key_root_pc,
            "target_key_mode": self.target_key_mode,
            "source_bpm": round(self.source_bpm, 2),
            "target_bpm": round(self.target_bpm, 2),
            "duration_sec": round(self.duration_sec, 3),
            "time_signature": self.time_signature,
            "axis_map": {
                "tonic_pc": self.axis_map.tonic_pc,
                "dominant_pc": self.axis_map.dominant_pc,
                "axis_label": self.axis_map.axis_label,
                "pairs": [list(p) for p in self.axis_map.pairs],
                "mapping": {str(k): v for k, v in self.axis_map.mapping.items()},
            },
            "chord_comparison": [
                {
                    "bar": oc.bar_index + 1,
                    "start_sec": oc.start_sec,
                    "end_sec": oc.end_sec,
                    "original": oc.symbol,
                    "original_roman": oc.roman_numeral,
                    "inverted": ic.symbol,
                    "inverted_roman": ic.roman_numeral,
                }
                for oc, ic in zip(self.original_chords, self.inverted_chords)
            ],
            "arrangement_style": self.arrangement_style,
            "ace_step_prompt": self.ace_step_prompt,
            "ace_step_lyrics_structure": self.ace_step_lyrics_structure,
            "transformation_notes": list(self.transformation_notes),
        }


def negative_harmony_pc(pitch_class: int, tonic_pc: int) -> int:
    """Reflexión exacta de Armonía Negativa de Ernst Levy / Jacob Collier: p' = (2*T + 7 - p) mod 12."""
    return (2 * tonic_pc + 7 - pitch_class) % 12


def build_negative_axis_map(tonic_pc: int) -> HarmonicAxisMap:
    """Construye los 6 pares de reflexión sobre el eje tónica–quinta."""
    dom_pc = (tonic_pc + 7) % 12
    mapping = {pc: negative_harmony_pc(pc, tonic_pc) for pc in range(12)}
    seen = set()
    pairs: List[Tuple[int, int]] = []
    for pc in range(12):
        inv = mapping[pc]
        key = tuple(sorted((pc, inv)))
        if key not in seen:
            seen.add(key)
            pairs.append((pc, inv))
    m3 = NOTE_NAMES_SHARP[(tonic_pc + 3) % 12]
    M3 = NOTE_NAMES_SHARP[(tonic_pc + 4) % 12]
    axis_label = f"Eje {NOTE_NAMES_SHARP[tonic_pc]}/{NOTE_NAMES_SHARP[dom_pc]} (entre {m3} y {M3})"
    return HarmonicAxisMap(
        tonic_pc=tonic_pc,
        dominant_pc=dom_pc,
        axis_label=axis_label,
        pairs=pairs,
        mapping=mapping,
    )


def identify_chord_from_pcs(pitch_classes: Sequence[int], preferred_root: int | None = None) -> Tuple[int, str, List[int]]:
    """Identifica el acorde musicalmente más idiomático para un conjunto de clases de altura."""
    pc_set = sorted({int(p) % 12 for p in pitch_classes})
    if not pc_set:
        return 0, "maj", [0, 4, 7]

    best_score = -1e9
    best_root = pc_set[0]
    best_qual = "maj"

    for candidate_root in pc_set:
        rel_set = {(p - candidate_root) % 12 for p in pc_set}
        for qual, spec_ivs in IDENTIFY_CHORD_SPECS:
            spec_set = set(spec_ivs)
            inter = len(rel_set & spec_set)
            union = len(rel_set | spec_set)
            jaccard = inter / float(union) if union else 0.0
            exact_bonus = 0.25 if rel_set == spec_set else 0.0
            # Prioriza tríadas/séptimas funcionales claras (ej. Fm6 / Dm7b5 / Cm / Eb)
            func_bonus = 0.06 if qual in ("maj", "min") else (0.04 if qual in ("maj7", "min7", "7", "min6") else 0.0)
            pref_bonus = 0.03 if (preferred_root is not None and candidate_root == preferred_root % 12) else 0.0
            score = jaccard + exact_bonus + func_bonus + pref_bonus
            if score > best_score:
                best_score = score
                best_root = candidate_root
                best_qual = qual

    return best_root, best_qual, pc_set


def chord_to_roman_numeral(root_pc: int, quality: str, key_root_pc: int, key_mode: str) -> str:
    """Calcula el cifrado en números romanos respecto a la tonalidad."""
    deg = (root_pc - key_root_pc) % 12
    major_map = {
        0: "I",
        1: "bII",
        2: "II",
        3: "bIII",
        4: "III",
        5: "IV",
        6: "#IV",
        7: "V",
        8: "bVI",
        9: "VI",
        10: "bVII",
        11: "VII",
    }
    base = major_map[deg]
    is_minor_family = quality in ("min", "min7", "min6", "dim", "m7b5")
    rn = base.lower() if is_minor_family else base
    if quality in ("maj7", "min7", "7", "dim", "aug", "sus4", "sus2", "m7b5"):
        ext = "°" if quality == "dim" else ("ø7" if quality == "m7b5" else ("+" if quality == "aug" else quality.replace("min", "")))
        rn = f"{rn}{ext}"
    elif quality == "min6":
        rn = f"{rn}6"
    elif quality == "maj6":
        rn = f"{rn}6"
    return rn


def _transform_single_chord(
    chord: ChordEvent,
    key_root: int,
    key_mode: str,
    strategy: str,
    transpose: int,
) -> ChordEvent:
    """Transforma un acorde individual según la estrategia armónica elegida."""
    pcs = chord.pitch_classes or [(chord.root_pc + iv) % 12 for iv in ((0, 3, 7) if "min" in chord.quality else (0, 4, 7))]

    if strategy in ("negative_harmony", "anti_match_pro"):
        reflected = [negative_harmony_pc(p, key_root) for p in pcs]
        # En Armonía Negativa, el reflejo de la quinta del acorde original suele ser la nueva fundamental
        fifth_ref = negative_harmony_pc((chord.root_pc + 7) % 12, key_root)
        new_root, new_qual, new_pcs = identify_chord_from_pcs(reflected, preferred_root=fifth_ref)
    elif strategy == "modal_mirror":
        # Espejo de grados alrededor de la tónica + inversión de modalidad (Mayor <-> menor)
        rel = (chord.root_pc - key_root) % 12
        mirrored_rel = (-rel) % 12
        new_root = (key_root + mirrored_rel) % 12
        flip_map = {
            "maj": "min7",
            "min": "maj7",
            "maj7": "min7",
            "min7": "maj7",
            "7": "min6",
            "dim": "sus4",
            "sus4": "sus2",
            "sus2": "min7",
        }
        new_qual = flip_map.get(chord.quality, "min" if key_mode == "major" else "maj")
        spec = dict(IDENTIFY_CHORD_SPECS).get(new_qual, (0, 3, 7))
        new_pcs = sorted({(new_root + iv) % 12 for iv in spec})
    elif strategy == "neo_riemannian":
        # Compuesto PLR + sustitución tritonal para dominantes
        if chord.quality == "7" or (chord.root_pc - key_root) % 12 == 7:
            # Sustitución tritonal (V7 -> bII7/maj7)
            new_root = (chord.root_pc + 6) % 12
            new_qual = "maj7"
        elif chord.quality in ("maj", "maj7"):
            # Operación L (Leittonwechsel: C -> Em) + P -> E/Em7 o R -> Am7
            new_root = (chord.root_pc + 4) % 12
            new_qual = "min7"
        elif chord.quality in ("min", "min7"):
            # Operación L inversa (Am -> Fmaj7)
            new_root = (chord.root_pc - 4) % 12
            new_qual = "maj7"
        else:
            new_root = (chord.root_pc + 3) % 12
            new_qual = "min7"
        spec = dict(IDENTIFY_CHORD_SPECS).get(new_qual, (0, 4, 7))
        new_pcs = sorted({(new_root + iv) % 12 for iv in spec})
    elif strategy == "chromatic_mediant":
        # Desplazamiento por tercera cromática según posición par/impar con cambio de color
        shift = 4 if (chord.bar_index % 2 == 0) else 8
        new_root = (chord.root_pc + shift) % 12
        new_qual = "maj7" if chord.quality in ("min", "min7") else "min7"
        spec = dict(IDENTIFY_CHORD_SPECS).get(new_qual, (0, 3, 7))
        new_pcs = sorted({(new_root + iv) % 12 for iv in spec})
    else:
        # Fallback seguro a Armonía Negativa
        reflected = [negative_harmony_pc(p, key_root) for p in pcs]
        new_root, new_qual, new_pcs = identify_chord_from_pcs(reflected)

    # Aplicar transposición tonal para distancia adicional de fingerprinting
    if transpose != 0:
        new_root = (new_root + transpose) % 12
        new_pcs = sorted({(p + transpose) % 12 for p in new_pcs})

    return ChordEvent(
        start_sec=chord.start_sec,
        end_sec=chord.end_sec,
        bar_index=chord.bar_index,
        root_pc=new_root,
        quality=new_qual,
        confidence=chord.confidence,
        pitch_classes=new_pcs,
    )


def optimize_voice_leading(chords: List[ChordEvent], center_midi: int = 58) -> List[List[int]]:
    """Genera voicings MIDI (3-4 notas en registro medio) minimizando los saltos entre acordes."""
    voicings: List[List[int]] = []
    prev_notes: List[int] | None = None

    for chord in chords:
        pcs = chord.pitch_classes or [chord.root_pc, (chord.root_pc + 4) % 12, (chord.root_pc + 7) % 12]
        # Asegura al menos 3 voces y máximo 4 para claridad armónica
        pcs = pcs[:4]

        if prev_notes is None:
            # Voicing inicial centrado cerca de center_midi (Bb3 / C4)
            notes = []
            for pc in pcs:
                candidates = [pc + 12 * octv for octv in range(3, 7)]
                best = min(candidates, key=lambda n: abs(n - center_midi))
                notes.append(best)
            notes = sorted(set(notes))
        else:
            # Elige la octava más cercana al voicing anterior para conducción suave
            notes = []
            for idx, pc in enumerate(pcs):
                ref = prev_notes[min(idx, len(prev_notes) - 1)]
                candidates = [pc + 12 * octv for octv in range(3, 7) if 48 <= pc + 12 * octv <= 74]
                best = min(candidates, key=lambda n: abs(n - ref) + 0.15 * abs(n - center_midi))
                notes.append(best)
            notes = sorted(set(notes))

        voicings.append(notes)
        prev_notes = notes
    return voicings


def _invert_melody_contour(
    melody: List[MelodyNote],
    chords: List[ChordEvent],
    key_root: int,
    target_key_root: int,
    target_key_mode: str,
    bpm_ratio: float,
    config: TransformConfig,
    new_duration: float,
) -> List[MelodyNote]:
    """Invierte el contorno melódico alrededor del eje armónico, cuantiza a la nueva armonía y desplaza ritmo."""
    if not melody:
        return []

    target_scale = (0, 2, 4, 5, 7, 9, 11) if target_key_mode == "major" else (0, 2, 3, 5, 7, 8, 10)
    scale_pcs = {(target_key_root + iv) % 12 for iv in target_scale}

    pitches = [n.midi_pitch for n in melody if n.midi_pitch > 0]
    pivot = int(round(float(np.median(pitches)))) if pitches else 67
    beat_sec_new = 60.0 / max(40.0, 120.0)
    if chords:
        avg_bar = float(np.mean([c.end_sec - c.start_sec for c in chords]))
        beat_sec_new = max(0.25, avg_bar / 4.0)
    disp_sec = config.rhythmic_displacement_beats * beat_sec_new

    out: List[MelodyNote] = []
    for note in melody:
        t0 = note.start_sec / bpm_ratio + disp_sec
        t1 = note.end_sec / bpm_ratio + disp_sec
        if t0 >= new_duration - 0.1:
            continue
        t1 = min(new_duration, max(t0 + 0.12, t1))

        if config.invert_melody:
            # Reflexión de contorno melódico (saltos ascendentes -> descendentes)
            mirrored = pivot - (note.midi_pitch - pivot) + config.transpose_semitones
        else:
            mirrored = note.midi_pitch + config.transpose_semitones
        mirrored = int(np.clip(mirrored, 58, 84))

        # Cuantiza al acorde invertido activo o escala destino para 100% musicalidad
        active_chord = next((c for c in chords if c.start_sec <= t0 < c.end_sec), chords[-1] if chords else None)
        allowed_pcs = set(active_chord.pitch_classes) if active_chord else scale_pcs
        allowed_pcs = allowed_pcs | scale_pcs

        best_pitch = mirrored
        best_cost = 999.0
        for cand in range(mirrored - 3, mirrored + 4):
            pc = cand % 12
            if pc in allowed_pcs:
                chord_bonus = -0.35 if (active_chord and pc in active_chord.pitch_classes) else 0.0
                cost = abs(cand - mirrored) + chord_bonus
                if cost < best_cost:
                    best_cost = cost
                    best_pitch = cand

        out.append(
            MelodyNote(
                start_sec=round(t0, 3),
                end_sec=round(t1, 3),
                midi_pitch=int(np.clip(best_pitch, 58, 84)),
                velocity=note.velocity,
            )
        )
    return out


def _choose_arrangement_style(dna: MusicalDNA, target_mode: str, requested: str) -> Tuple[str, str]:
    """Selecciona una paleta tímbrica fresca y complementaria que preserve el vibe sin clonar el timbre original."""
    palettes = {
        "synthwave": (
            "Analog Synthwave & Neon Pop",
            "lush analog poly-synths, Juno chorus pads, warm Rhodes electric piano, punchy 80s-modern hybrid drums, deep Moog sub-bass, shimmering stereo arpeggios, wide studio master",
        ),
        "neo_soul": (
            "Modern Neo-Soul & Rhodes Groove",
            "warm Fender Rhodes electric piano, silky jazz-inflected inverted harmonies, deep round fingered bass, crisp pocket drums with subtle swing, airy guitar harmonics, analog tape warmth",
        ),
        "cinematic_pop": (
            "Cinematic Electronic Pop",
            "widescreen orchestral strings blended with modern felt piano, pulsing analog bass, deep cinematic percussion, crystalline synth plucks, lush hall reverb, broadcast-ready commercial production",
        ),
        "deep_house": (
            "Melodic Deep House & Chill Club",
            "hypnotic warm chord stabs, rolling deep sub-bass, crisp four-on-the-floor kick and shuffled hi-hats, atmospheric vocal-chop textures, clean club stereo width, polished modern master",
        ),
        "acoustic_indie": (
            "Indie Organic Studio Band",
            "intimate warm acoustic piano, clean reverb-drenched electric guitar chords, live brushed snare and organic kit, melodic fretless bass, warm console saturation, studio clarity",
        ),
    }
    if requested != "auto" and requested in palettes:
        return palettes[requested]

    # Auto-selección inteligente complementaria al ADN de entrada
    if dna.bpm >= 120:
        return palettes["deep_house"] if target_mode == "minor" else palettes["synthwave"]
    if dna.bpm >= 98:
        return palettes["cinematic_pop"] if dna.brightness_hz > 1700 else palettes["neo_soul"]
    return palettes["cinematic_pop"] if target_mode == "minor" else palettes["acoustic_indie"]


def _build_ace_step_prompts(
    dna: MusicalDNA,
    target_key: str,
    target_bpm: float,
    inverted_chords: List[ChordEvent],
    sections: List[SectionEvent],
    style_title: str,
    style_desc: str,
    strategy_name: str,
) -> Tuple[str, str]:
    """Genera el prompt profesional y las etiquetas estructurales optimizadas para ACE-Step 1.5 / 1.5 XL."""
    unique_prog: List[str] = []
    for c in inverted_chords[:8]:
        if not unique_prog or unique_prog[-1] != c.symbol:
            unique_prog.append(c.symbol)
    prog_str = " - ".join(unique_prog[:6])

    mood_inv = (
        "sophisticated, bittersweet, emotionally rich, fresh original melody"
        if "Minor" in target_key
        else "luminous, uplifting, inspiring, fresh original melody"
    )
    caption = (
        f"{style_title}, {style_desc}, {mood_inv}, "
        f"key of {target_key}, {round(target_bpm)} BPM, "
        f"original chord progression ({prog_str}) built with {strategy_name}, "
        f"studio quality 48kHz stereo mix, crisp separation, professional mastering, instrumental"
    )

    lines = []
    for sec in sections:
        bar_chords = [c.symbol for c in inverted_chords[sec.start_bar : sec.end_bar]]
        chord_hint = " | ".join(bar_chords[:4]) if bar_chords else prog_str
        lines.append(f"[{sec.label} - {chord_hint}]")
        lines.append("(instrumental melodic variation)")
    lyrics_struct = "\n".join(lines) if lines else "[Intro]\n[Verse]\n[Chorus]\n[Outro]"
    return caption, lyrics_struct


def transform_musical_dna(dna: MusicalDNA, config: TransformConfig) -> TransformedBlueprint:
    """Aplica el motor completo de Armonías Inversas y recursos anti-copyright sobre un MusicalDNA."""
    strategy = config.strategy if config.strategy in STRATEGY_METADATA else "negative_harmony"
    strategy_name = STRATEGY_METADATA[strategy]["name"]

    # En modo anti_match_pro garantizamos desplazamiento mínimo de BPM y transposición
    transpose = config.transpose_semitones
    bpm_shift_pct = config.bpm_shift_percent
    if strategy == "anti_match_pro":
        if transpose == 0:
            transpose = 3
        if abs(bpm_shift_pct) < 3.0:
            bpm_shift_pct = 5.5

    target_bpm = round(float(np.clip(dna.bpm * (1.0 + bpm_shift_pct / 100.0), 68.0, 172.0)), 1)
    bpm_ratio = target_bpm / max(40.0, dna.bpm)
    new_duration = round(dna.duration_sec / bpm_ratio, 3)

    # Polaridad tonal destino (Armonía Negativa y Espejo Modal invierten Mayor <-> menor)
    if strategy in ("negative_harmony", "anti_match_pro", "modal_mirror"):
        target_mode = "minor" if dna.key_mode == "major" else "major"
    else:
        target_mode = dna.key_mode

    target_key_root = (dna.key_root_pc + transpose) % 12
    target_key_name = f"{NOTE_NAMES_SHARP[target_key_root]} {'Major' if target_mode == 'major' else 'Minor'}"
    axis_map = build_negative_axis_map(dna.key_root_pc)

    # Anotar números romanos originales y generar acordes invertidos re-escalados al nuevo tempo
    orig_chords: List[ChordEvent] = []
    inv_chords: List[ChordEvent] = []
    for c in dna.chords:
        oc = ChordEvent(
            start_sec=c.start_sec,
            end_sec=c.end_sec,
            bar_index=c.bar_index,
            root_pc=c.root_pc,
            quality=c.quality,
            confidence=c.confidence,
            pitch_classes=list(c.pitch_classes),
            roman_numeral=chord_to_roman_numeral(c.root_pc, c.quality, dna.key_root_pc, dna.key_mode),
        )
        orig_chords.append(oc)

        ic = _transform_single_chord(oc, dna.key_root_pc, dna.key_mode, strategy, transpose)
        ic.start_sec = round(oc.start_sec / bpm_ratio, 3)
        ic.end_sec = round(min(new_duration, oc.end_sec / bpm_ratio), 3)
        ic.roman_numeral = chord_to_roman_numeral(ic.root_pc, ic.quality, target_key_root, target_mode)
        inv_chords.append(ic)

    voicings = optimize_voice_leading(inv_chords) if config.voice_leading else [
        [c.root_pc + 48, (c.root_pc + 4) % 12 + 48, (c.root_pc + 7) % 12 + 48] for c in inv_chords
    ]

    # Escalar secciones al nuevo tempo
    new_sections = [
        SectionEvent(
            label=s.label,
            start_sec=round(s.start_sec / bpm_ratio, 3),
            end_sec=round(min(new_duration, s.end_sec / bpm_ratio), 3),
            start_bar=s.start_bar,
            end_bar=s.end_bar,
            energy=s.energy,
        )
        for s in dna.sections
    ]

    inverted_melody = _invert_melody_contour(
        dna.melody,
        inv_chords,
        dna.key_root_pc,
        target_key_root,
        target_mode,
        bpm_ratio,
        config,
        new_duration,
    )

    style_title, style_desc = _choose_arrangement_style(dna, target_mode, config.reorchestrate_style)
    caption, lyrics_struct = _build_ace_step_prompts(
        dna,
        target_key_name,
        target_bpm,
        inv_chords,
        new_sections,
        style_title,
        style_desc,
        strategy_name,
    )

    notes = [
        f"Estrategia: {strategy_name} ({axis_map.axis_label}).",
        f"Tonalidad transformada: {dna.key_name} → {target_key_name} (transposición {transpose:+d} semitonos).",
        f"Tempo ajustado: {dna.bpm:.1f} BPM → {target_bpm:.1f} BPM ({bpm_shift_pct:+.1f}%).",
        f"Contorno melódico: {'Espejado alrededor del eje + cuantizado a la nueva armonía' if config.invert_melody else 'Re-armonizado'} (desplazamiento rítmico {config.rhythmic_displacement_beats:.2f} tiempos).",
        f"Re-orquestación tímbrica: {style_title} (0% reutilización de audio original).",
    ]

    return TransformedBlueprint(
        strategy=strategy,
        strategy_name=strategy_name,
        source_key=dna.key_name,
        target_key=target_key_name,
        target_key_root_pc=target_key_root,
        target_key_mode=target_mode,
        source_bpm=dna.bpm,
        target_bpm=target_bpm,
        duration_sec=new_duration,
        time_signature=dna.time_signature,
        axis_map=axis_map,
        original_chords=orig_chords,
        inverted_chords=inv_chords,
        voicings=voicings,
        inverted_melody=inverted_melody,
        sections=new_sections,
        arrangement_style=style_title,
        ace_step_prompt=caption,
        ace_step_lyrics_structure=lyrics_struct,
        transformation_notes=notes,
    )
