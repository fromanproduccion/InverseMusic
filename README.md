# InverseMusic

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fromanproduccion/InverseMusic/blob/main/colab/InverseMusic_Colab.ipynb)

**Aplicación profesional de escritorio (macOS & Windows) para generar música original inspirada en una canción de referencia mediante Armonías Inversas (*Negative Harmony*), ACE-Step 1.5 XL (Licencia MIT) y Auditoría Anti-Copyright de 5 Ejes.**

![InverseMusic Studio UI](docs/inversemusic_studio_preview.png)

---

## ¿Qué hace InverseMusic?

1. **Extracción de ADN Musical (MIR):** Cargá cualquier archivo `WAV`, `FLAC`, `MP3`, `M4A` u `OGG`. InverseMusic aplica separación armónico-percusiva (HPSS), estima BPM, tonalidad (*Krumhansl-Schmuckler*), progresión de acordes sincronizada al compás (*Viterbi*), contorno melódico dominante, estructura de secciones (`Intro`, `Verse`, `Chorus`, `Bridge`, `Outro`) y perfil tímbrico.
2. **Cortafuegos Armónico-Simbólico (0% Audio Original Reutilizado):**
   * **Armonía Negativa (Ernst Levy / Jacob Collier):** Reflexión matemática exacta sobre el eje Tónica–Quinta $p' = (2T + 7 - p) \pmod{12}$ que preserva la tensión y resolución funcional mientras invierte intervalos y polaridad (`C – G – Am – F` → `Cm – Fm – Eb – Gm`).
   * **5 Estrategias Curadas:** `Anti-Copyright Pro`, `Armonía Negativa`, `Espejo Modal Paralelo`, `Neo-Riemanniana (PLR + Tritono)` y `Mediantes Cromáticas Cinemáticas`.
   * **Recursos adicionales anti-match:** Inversión de contorno melódico, desplazamiento rítmico, *voice-leading* optimizado, transposición tonal, ajuste de BPM y re-orquestación tímbrica completa.
3. **Motor Open-Source Más Avanzado con Licencia Comercial (2026): ACE-Step 1.5 XL (4B DiT · MIT):**
   * Elegimos **ACE-Step 1.5 / 1.5 XL** (48 kHz estéreo, licencia **MIT** comercial, soporte CUDA / Apple Silicon MPS / CPU) tras auditar el ecosistema open-source 2026 (modelos como YuE2 y HeartMuLa usan licencias `CC BY-NC 4.0` que prohíben uso comercial).
   * **Modo Guía Invertida (Seguro):** En lugar de pasar la canción original al modelo, InverseMusic renderiza una pista guía 100% nueva desde el MIDI invertido y condiciona a ACE-Step 1.5 con esa guía (`audio_cover_strength` acotado a `0.25–0.65`), o bien en modo `Blueprint Puro` (`text2music`, 0% audio de entrada).
   * **Motor Integrado `Studio Hybrid Synth (48 kHz)`:** Funciona al instante en cualquier Mac o Windows **sin GPU ni descargas previas**, con Rhodes FM, Pad Unison, Bajo analógico, Lead expresivo, Batería humanizada, Sidechain y Reverb estéreo algorítmica.
4. **Mastering Profesional Integrado (-14.0 LUFS / -1.0 dBTP):** Filtro subsónico 28 Hz, EQ tonal, imagen Mid/Side con sub-graves mono, compresor *bus glue* + saturación de cinta, normalización **ITU-R BS.1770 LUFS** y limitador True-Peak.
5. **Auditoría Anti-Copyright en 5 Ejes + Exportación DAW:** Mide Distancia Armónica, Contorno Melódico (invariante a transposición), Huella Espectral MFCC (proxy de Content ID), Ritmo y Divergencia Tonal. Si el puntaje baja del umbral, escala automáticamente la transformación. Exporta **Master WAV 24-bit / FLAC**, **Stems**, **MIDI multipista (`.mid`)** y **Certificado de Auditoría (`.md`/`.json`)**.

> **Pre-Mortem completo:** Consultá [`docs/PREMORTEM.md`](docs/PREMORTEM.md) para ver los 10 conflictos técnicos, musicales, legales y de hardware analizados y resueltos en el diseño.

---

## 📦 Instaladores para macOS y Windows

Cada release compila automáticamente instaladores nativos vía **GitHub Actions** (`.github/workflows/build-installers.yml`) sin necesidad de instalar Python:

* **macOS Apple Silicon (M1/M2/M3/M4):** `InverseMusic-macOS-arm64.pkg` y `.dmg`
* **macOS Intel:** `InverseMusic-macOS-x86_64.pkg` y `.dmg`
* **Windows 10/11:** `InverseMusic-Setup.exe` (asistente en español sin permisos de administrador) y `InverseMusic-Windows-Portable.zip`

---

## Instalación local (Desarrollo / CLI)

```bash
git clone https://github.com/fromanproduccion/InverseMusic.git
cd InverseMusic
python3 -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
inversemusic                  # Abre la app de escritorio
```

### Activar generación neural ACE-Step 1.5 XL (opcional, GPU NVIDIA o Apple Silicon)

```bash
pip install -e ".[media,ai]"
# Luego hacé clic en "Modelos IA (MIT)" dentro de la app para descargar ACE-Step 1.5 XL o Turbo con 1 clic.
```

### Uso por línea de comandos (CLI)

```bash
inversemusic-cli mi_cancion.wav -o salida_inversa --strategy anti_match_pro --stems
```

---

## Ejemplos Verificados (Audio 48 kHz + MIDI + Certificado)

La carpeta [`examples/results/`](examples/results/) incluye 3 casos reales ejecutados de punta a punta con audio **Original vs Inverse Master (`.ogg` 48 kHz)**, **MIDI multipista DAW (`.mid`)** y **Certificado Anti-Copyright (`.md`/`.json`)**:

| # | Referencia Original | Transformación InverseMusic | Acordes (Original → Inverso) | Originalidad (5 Ejes) | Mastering | Tiempo CPU |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: |
| **1** | Pop-Synth Anthem (`C Major`, 123 BPM) | `D# Minor`, 130.4 BPM · *Anti-Copyright Pro* (Synthwave) | `C–G–Am–F` → `D#m–G#m–F#–A#m` | **79.0%** (`BAJO RIESGO`) | `-14.0 LUFS` · `-2.44 dBTP` | `1.70 s` |
| **2** | Cinematic Lo-Fi (`C Major / Am`, 89 BPM) | `D# Minor`, 94.0 BPM · *Armonía Negativa* (Neo-Soul) | `Am–F–Csus2–G` → `F#–A#m–D#sus4–G#m` | **78.5%** (`BAJO RIESGO`) | `-14.0 LUFS` · `-2.03 dBTP` | `2.34 s` |
| **3** | Electronic Deep House (`G# / Fm`, 123 BPM) | `B Minor`, 129.8 BPM · *Anti-Copyright Pro* (Deep House) | `Fm7–C#maj7–G#–D#` → `Bm7–Dmaj7–Bm–Em` | **79.5%** (`BAJO RIESGO`) | `-14.0 LUFS` · `-2.54 dBTP` | `1.65 s` |

Podés regenerar los 3 ejemplos en cualquier momento ejecutando:
```bash
python examples/generate_examples.py
```

---

## Pruebas

```bash
pytest -v
```

---

## Aviso Legal

InverseMusic está diseñado para transformar radicalmente la armonía, melodía, tempo y timbre sin reutilizar ninguna muestra del archivo fuente, reduciendo drásticamente el riesgo de coincidencias de fingerprinting acústico y Content ID. Sin embargo, ninguna herramienta automatizada constituye asesoramiento jurídico ni garantía legal absoluta: la *similitud sustancial* depende de cada jurisdicción y se recomienda siempre revisión auditiva profesional antes de distribuir comercialmente.
