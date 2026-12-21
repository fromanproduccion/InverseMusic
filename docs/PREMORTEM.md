# InverseMusic — Pre-Mortem de Ingeniería, Música, Legalidad y Rendimiento

> *"Imaginemos que pasaron 6 meses desde el lanzamiento de InverseMusic y el proyecto fracasó o generó reclamos graves. ¿Qué salió mal y cómo lo prevenimos desde la línea 1 de código?"*

Este documento analiza **10 modos críticos de fallo** detectados antes de escribir la arquitectura y detalla la **mitigación concreta implementada** en InverseMusic.

---

## 1. Conflicto de Licencias de Modelos Open-Source (Trampa Legal "Open-Weights ≠ Uso Comercial")

* **Escenario de fallo:** Elegir el modelo más sonado en benchmarks sin auditar la licencia de sus pesos. En 2026, dos gigantes open-weights —**YuE2** y **HeartMuLa / MuLaCover**— usan licencia **CC BY-NC 4.0** (y `MODEL_LICENSE` adicional en HeartMuLa que **prohíbe explícitamente el uso comercial de las canciones generadas**). Un creador o estudio que monetice en Spotify, YouTube o publicidad violaría la licencia del modelo.
* **Solución en InverseMusic:**
  * **Motor neural principal:** **ACE-Step 1.5 / ACE-Step 1.5 XL (4B DiT)** (ACE Studio & StepFun, 2026), bajo licencia **MIT** tanto en código como en pesos, permitiendo uso comercial irrestricto de las obras generadas.
  * **Aislamiento de backends:** Arquitectura modular (`ModelBackend`) que etiqueta explícitamente la licencia de cada checkpoint antes de descargar (`MIT · Uso comercial permitido`).

---

## 2. Fuga de Copyright / "Cover Demasiado Cercano" (Riesgo de Content ID y Similitud Sustancial)

* **Escenario de fallo:** Alimentar la canción original directamente a un modo *audio-to-audio / cover* con fuerza alta (`audio_cover_strength >= 0.75`). Aunque cambien los timbres, el modelo conserva la melodía vocal, el fraseo rítmico y la progresión armónica idéntica → **dispara YouTube Content ID** y constituye una obra derivada no autorizada.
* **Solución en InverseMusic (Cortafuegos Armónico-Simbólico de 3 Capas):**
  1. **Cero reutilización de samples originales:** La canción de entrada **nunca** se mezcla ni se pasa directamente como audio de salida. Solo se extrae su *ADN musical simbólico* (BPM, tonalidad, acordes por compás, contorno melódico, estructura de secciones, energía y perfil tímbrico).
  2. **Transformación matemática obligatoria antes de sintetizar:**
     * **Armonía Negativa (Ernst Levy / Jacob Collier):** Reflexión sobre el eje tónica–quinta $p' = (2T + 7 - p) \pmod{12}$, preservando la gravedad funcional (tensión/resolución) mientras invierte cada intervalo y polaridad (Mayor ↔ menor).
     * **Inversión de Contorno Melódico:** Espejado interválico del contorno melódico alrededor del eje armónico + desplazamiento rítmico.
     * **Sustituciones avanzandas opcionales:** Intercambio modal paralelo, transformaciones Neo-Riemannianas (PLR) + sustitución tritonal, mediantes cromáticas, cambio de BPM (±4–9%), transposición tonal (±2–5 semitonos) y re-orquestación tímbrica.
  3. **Condicionamiento seguro en ACE-Step 1.5:**
     * *Modo Guía Invertida (Recomendado):* Primero se renderiza un **audio guía 100% nuevo** a partir del MIDI transformado (ya invertido) y ese guía alimenta a ACE-Step 1.5 (`audio_cover_strength` acotado a `0.35–0.60`), nunca el audio original.
     * *Modo Blueprint Puro (`text2music`):* Cero entrada de audio; solo blueprint textual estructurado (`caption`, `keyscale`, `bpm`, progresión invertida y secciones).
  4. **Auditor Automático de Originalidad (5 Ejes):** Mide similitud cromática (CQT), correlación de contorno melódico, distancia espectral/MFCC (proxy de fingerprinting acústico), correlación rítmica de *onsets* y divergencia tonal/BPM. Si el puntaje de originalidad cae por debajo del umbral configurado (por defecto 72%), el motor **escala automáticamente la intensidad de transformación y regenera**.
* **Aviso legal transparente:** Ningún algoritmo puede otorgar garantía jurídica absoluta (la *similitud sustancial* es una determinación legal). InverseMusic reduce drásticamente el riesgo técnico/acústico y exporta un **Certificado de Auditoría de Transformación** (`audit_report.json` / `.md`), pero recomienda revisión humana final antes de distribución comercial.

---

## 3. Armonía Inversa "Matemáticamente Correcta" pero Musicalmente Disonante o Aburrida

* **Escenario de fallo:** Invertir frecuencias brutas en el dominio FFT (inversión espectral) produce ruido metálico inutilizable; o reflejar notas sin *voice-leading* genera saltos erráticos de bajo, choques de segunda menor y cadencias rotas.
* **Solución en InverseMusic:**
  * La inversión opera **en el dominio de teoría musical (clases de altura y funciones armónicas)**, nunca invirtiendo el espectro bruto.
  * **Voice-leading optimizado:** El motor elige inversiones de acorde (`root`, `1st`, `2nd`) que minimizan la distancia total de semitonos respecto al acorde previo, mantiene el bajo en registro sólido (E1–G2) y resuelve sensible/subtónica de manera idiomática.
  * **5 Estrategias Musicales Curadas:**
    1. `negative_harmony` (Eje tónica–quinta clásico Levy/Collier)
    2. `modal_mirror` (Espejo modal paralelo + sustitución diatónica)
    3. `neo_riemannian` (Operaciones PLR + sustitución tritonal jazz/cinemática)
    4. `chromatic_mediant` (Giros de tercera cromática estilo banda sonora moderna)
    5. `anti_match_pro` (Máxima distancia anti-copyright: Armonía Negativa + Inversión Melódica + Shift BPM/Tonalidad + Re-orquestación)

---

## 4. Fragmentación de Hardware entre macOS (Apple Silicon / Intel) y Windows (NVIDIA CUDA / AMD / CPU)

* **Escenario de fallo:** El código asume `cuda` y falla en Mac con `RuntimeError`, o colapsa con OOM en GPUs de 6–8 GB de VRAM, o sufre bugs de `bfloat16`/MPS en Apple Silicon.
* **Solución en InverseMusic:**
  * `DeviceProfile` inteligente que detecta automáticamente `CUDA` (con VRAM exacta), `Apple Silicon MPS` (con memoria unificada), o `CPU` (con núcleos disponibles).
  * **Selección automática de perfil de modelo:**
    * ≥ 12 GB VRAM / Apple Silicon ≥ 24 GB RAM → `ACE-Step 1.5 XL Turbo (4B DiT)` (`bf16`/`fp16`).
    * 6–11 GB VRAM / Apple Silicon 16 GB RAM → `ACE-Step 1.5 Turbo (2B DiT)` con *CPU offload* (< 4 GB VRAM).
    * Sin GPU / CPU-only / Modo Instantáneo → **Motor Pro Hybrid Synth Studio** (síntesis polifónica de 48 kHz + mastering) funcionando de inmediato con cero descargas, o ACE-Step 1.5 en modo CPU/servidor remoto.
  * En MPS, fuerza `float32` / `float16` seguros en operaciones sin soporte `bfloat16` y libera caché (`torch.mps.empty_cache()` / `torch.cuda.empty_cache()`).

---

## 5. Congelamiento de la Interfaz (UI Freeze) y Crashes de Subprocesos de IA

* **Escenario de fallo:** Cargar PyTorch o ejecutar análisis FFT/síntesis en el hilo principal de Qt congela la ventana en macOS ("beachball") y Windows ("No responde"); si el modelo falla por VRAM, cierra toda la aplicación.
* **Solución en InverseMusic:**
  * **Arquitectura de Workers Aislados (`subprocess` + protocolo JSON-lines):** Todo procesamiento pesado (análisis MIR, generación neural ACE-Step 1.5, síntesis de estudio, mastering y auditoría) corre en subprocesos dedicados con progreso en tiempo real, cancelación limpia y aislamiento total de memoria.

---

## 6. Calidad de Audio Mediocre (Clipping, Falta de Pegada, Estéreo Plano, Ruido)

* **Escenario de fallo:** Salidas crudas con picos > 0 dBFS, volumen inconsistente (-24 LUFS o aplastado a -6 LUFS), desequilibrio de graves o sonido "MIDI barato" en modo vista previa.
* **Solución en InverseMusic:**
  * **Motor de Síntesis de Estudio (48 kHz Estéreo):** Osciladores analógicos con *unison detune*, piano eléctrico estilo Rhodes (síntesis FM de púas + campana), bajo con sub-armónico y envolvente de filtro resonante, lead expresivo con vibrato y portamento, batería sintetizada con humanización de velocidad y *micro-timing*, *sidechain ducking* musical y reverberación estéreo algorítmica (red Schroeder/Moorer).
  * **Cadena de Mastering Profesional Integrada:** Filtro subsónico (28 Hz) → EQ tonal balanceada → Estéreo Mid/Side → Compresor de bus *soft-knee* + saturación armónica cálida tipo cinta → Normalización **ITU-R BS.1770 / EBU R128 a -14.0 LUFS** → Limitador True-Peak a **-1.0 dBTP**.

---

## 7. Problemas de Formatos de Audio y Dependencias Nativas (`ffmpeg`, MP3/M4A/FLAC)

* **Escenario de fallo:** El usuario carga un `.mp3` o `.m4a` en Windows sin `ffmpeg` en el `PATH` y la app crashea.
* **Solución en InverseMusic:**
  * Cadena de decodificación resiliente con 4 niveles de respaldo: `soundfile` (WAV/FLAC/OGG nativo) → `PyAV` (`av`, incluye libavcodec embebido sin depender del sistema) → `ffmpeg` del sistema → lector PCM WAV puro en Python. Exportación garantizada en **WAV 24-bit / 48 kHz**, **FLAC**, **MIDI multitrack (`.mid`)** y **JSON/Markdown Audit Report**.

---

## 8. Errores de Análisis MIR en Mezclas Densas o Sin Batería

* **Escenario de fallo:** El detector de BPM marca el doble (240 en vez de 120) o la mitad (60), o el detector de acordes oscila caóticamente cada 100 ms por transitorios de percusión.
* **Solución en InverseMusic:**
  * Separación armónico-percusiva espectral (HPSS por filtro de mediana 2D) **antes** de estimar tonalidad y acordes.
  * Normalización de octava de BPM al rango musical natural (70–168 BPM) con prior gaussiano.
  * Decodificación de acordes sincronizada al pulso (*beat-synchronous*) con **suavizado de Viterbi** (matriz de transición armónica que penaliza saltos espúreos).
  * **Control manual completo en la UI:** El usuario siempre puede corregir tonalidad, BPM o cualquier acorde detectado antes de generar.

---

## 9. Fricción de Instalación y Empaquetado (macOS Gatekeeper & Windows SmartScreen)

* **Escenario de fallo:** Exigir al músico instalar Python, `git`, CUDA Toolkit y compilar ruedas C++ hace que 90% abandone.
* **Solución en InverseMusic:**
  * **CI/CD automatizado con GitHub Actions** que construye en cada release:
    * **macOS Apple Silicon (`arm64`) e Intel (`x86_64`):** `.pkg` con script `postinstall` y firma ad-hoc + `.dmg` arrastrable.
    * **Windows 10/11:** Instalador nativo `InverseMusic-Setup.exe` (Inno Setup en español, sin requerir permisos de administrador) + `InverseMusic-Windows-Portable.zip`.
  * **Gestor de Modelos integrado en la app:** Descarga bajo demanda de ACE-Step 1.5 en `~/.inversemusic/models` con verificación de espacio en disco, barra de progreso y soporte para conectar un servidor local ACE-Step 1.5 existente.

---

## 10. Reproducibilidad y Rendimiento en Tiempo Real

* **Escenario de fallo:** El usuario obtiene una versión increíble pero no puede reproducirla, iterarla o llevarla a su DAW (Ableton, Logic, FL Studio, Cubase).
* **Solución en InverseMusic:**
  * **Semilla determinística (`seed`)** + manifiesto completo del proyecto (`project.json`) con caché por etapas (re-generar con otro estilo no vuelve a analizar la canción).
  * **Exportación DAW-Ready:** Además del master 48 kHz, exporta el archivo **MIDI multitrack (`.mid`)** (pistas separadas: Acordes Invertidos, Bajo, Melodía Invertida, Arpegio, Ritmo) para producción híbrida en cualquier DAW profesional.
