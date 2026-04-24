# Vision API Local (Moondream2 · LLaVA 1.5 · Qwen2-VL + FastAPI + CV)

Proyecto autocontenido con arquitectura MVC para describir imagenes y videos en espanol usando multiples modelos de vision-lenguaje locales, deteccion de escenas con OpenCV y evaluacion semantica (BERTScore + SeMaScore).

## 1. Caracteristicas

- Ejecucion local/offline despues de la descarga inicial de modelos.
- **Tres modelos de vision-lenguaje seleccionables desde la UI:**
  - `moondream2` — modelo ligero via MLX (Apple Silicon nativo, ~2 GB).
  - `llava-1.5-7b` — LLaVA 1.5 7B via Transformers en CPU (~13 GB, float32).
  - `qwen2-vl-2b` — Qwen2-VL 2B via Transformers en MPS (~4.4 GB, float16).
- Descripcion de imagen JPG/PNG.
  - Descripcion de video (max 180s) con deteccion de escenas por histogramas HSV.
- Deteccion de escenas configurable: `hsv`, `clip` (CLIP ViT-B/32) o `hybrid`.
- Comparacion multi-longitud (short / normal / long) para imagen y video.
- Traduccion local EN -> ES configurable (`opus_mt` o `nllb`).
- Audiodescripcion local configurable: motor nativo de macOS (`say`) o Bark (`suno/bark-small`).
- Metricas:
  - BERTScore sobre texto en espanol.
  - SeMaScore (similitud coseno de embeddings con `sentence-transformers`).
- API REST con FastAPI + UI web minimalista sin frameworks pesados.

## 2. Estructura MVC

```text
app/
  core/
    config.py
    services.py
  controllers/
    api.py
    web.py
  models/
    moondream_service.py
    translation_service.py
    video_service.py
    metrics_service.py
  schemas/
    dtos.py
  views/
    templates/index.html
    static/styles.css
main.py
scripts/
  prepare_models.py
  convert_hf_to_mlx.py
  start_server.sh
requirements.txt
README.md
.env.example
models/              # checkpoints locales (no incluido en git)
```

## 3. Requisitos del sistema

- macOS con Apple Silicon (M-series recomendado).
- Python 3.11 (recomendado y fijado para este proyecto).
- Xcode Command Line Tools (para ciertas dependencias nativas).

## 4. Instalacion

```bash
python3.11 -m venv ven
source ven/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Si ya tenias `ven` con otra version de Python (por ejemplo 3.13), recrealo con 3.11 para evitar conflictos de dependencias.

## 5. Descarga y conversion de modelos (paso online inicial)

Este paso se hace una sola vez. Luego puedes trabajar offline.

```bash
source ven/bin/activate
python scripts/prepare_models.py --models-dir models
```

El script descarga y convierte todos los modelos habilitados:

| Modelo | Repositorio HF | Tamano aprox. | Backend |
|---|---|---|---|
| moondream2 | `vikhyatk/moondream2` | ~2 GB | MLX |
| llava-1.5-7b | `llava-hf/llava-1.5-7b-hf` | ~13 GB | Transformers / CPU |
| qwen2-vl-2b | `Qwen/Qwen2-VL-2B-Instruct` | ~4.4 GB | Transformers / MPS |

Ademas descarga:
- Modelos de traduccion: `Helsinki-NLP/opus-mt-en-es`, `facebook/nllb-200-distilled-600M`
- Modelos para metricas: `bert-base-multilingual-cased`, `sentence-transformers/all-MiniLM-L6-v2`
- Modelo para deteccion semantica de escenas: `openai/clip-vit-base-patch32`
- Modelo de TTS offline: `suno/bark-small`

Si ya tienes los checkpoints descargados y solo necesitas reconvertir:

```bash
python scripts/prepare_models.py --models-dir models --skip-convert
```

## 6. Ejecucion local (offline)

```bash
source ven/bin/activate
python main.py
```

O:

```bash
chmod +x scripts/start_server.sh
./scripts/start_server.sh
```

Abrir:
- UI: `http://localhost:8000/`
- Docs API: `http://localhost:8000/docs`

## 7. Endpoints REST principales

### Salud

```bash
curl http://localhost:8000/api/health
```

### Listar modelos visuales disponibles

```bash
curl http://localhost:8000/api/visual-models
```

### Listar modelos de traduccion

```bash
curl http://localhost:8000/api/translation-models
```

### Describir imagen

```bash
curl -X POST http://localhost:8000/api/describe-image \
  -F "image=@/ruta/imagen.jpg" \
  -F "visual_model=qwen2-vl-2b" \
  -F "temperature=0.2" \
  -F "max_tokens=128" \
  -F "caption_length=normal" \
  -F "translation_model=opus_mt" \
  -F "reference_text=Una persona caminando por un parque"
```

`visual_model` puede ser `moondream2`, `llava-1.5-7b` o `qwen2-vl-2b`.

### Describir video

```bash
curl -X POST http://localhost:8000/api/describe-video \
  -F "video=@/ruta/video.mp4" \
  -F "visual_model=qwen2-vl-2b" \
  -F "scene_threshold=0.35" \
  -F "scene_detector=hybrid" \
  -F "clip_threshold=0.18" \
  -F "sample_fps=1.0" \
  -F "temperature=0.2" \
  -F "max_tokens=128" \
  -F "caption_length=normal" \
  -F "translation_model=nllb" \
  -F "reference_text=Resumen de referencia en espanol"
```

### Evaluar texto (solo metricas)

```bash
curl -X POST http://localhost:8000/api/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "generated_text": "Un perro corre en la playa",
    "reference_text": "Un can jugando en la orilla del mar"
  }'
```

## 8. Modelos de vision-lenguaje: diferencias y uso recomendado

| | moondream2 | llava-1.5-7b | qwen2-vl-2b |
|---|---|---|---|
| **Backend** | MLX | Transformers (CPU) | Transformers (MPS) |
| **Dispositivo** | MPS (Apple Silicon) | CPU | MPS → CPU (fallback) |
| **Precision** | float16 | float32 | float16 |
| **Tamano en disco** | ~2 GB | ~13 GB | ~4.4 GB |
| **Velocidad** | Muy rapida | Lenta (~min/imagen) | Rapida (~5-15 s) |
| **Calidad** | Buena (captions) | Alta (razonamiento) | Alta (vision general) |
| **temperatura** | Ignorada | Aplicada | Aplicada |
| **max_tokens** | Ignorado | Aplicado | Aplicado |
| **caption_length** | Controlado por modelo | Instruccion de prompt | Instruccion de prompt |

**Nota sobre LLaVA en CPU**: el modelo se carga con `low_cpu_mem_usage=True` para evitar el error `Invalid buffer size` de Metal/MPS. La inferencia puede tardar varios minutos en CPU.

**Nota sobre Qwen2-VL en MPS**: se carga en RAM primero (sin `device_map`) y luego se mueve capa a capa a MPS para evitar la asignacion de un buffer contiguo de ~5 GB que causa el mismo error de Metal.

## 9. Como se adapto Moondream2 a MLX

- La inferencia VLM se encapsula en `app/models/moondream_service.py`.
- El servicio soporta tres modelos: `moondream2` (MLX), `llava-1.5-7b` (Transformers/CPU), `qwen2-vl-2b` (Transformers/MPS).
- `moondream2` exige backend `mlx` y carga checkpoint convertido desde `models/moondream2-mlx` usando `mlx-vlm`.
- El script `scripts/prepare_models.py` descarga todos los checkpoints HF y ejecuta conversion a MLX para moondream2.
- Si cambia la CLI/version de `mlx-vlm`, ajusta ese comando segun la documentacion de tu version instalada.

## 10. Como se fuerza salida final en espanol

1. El modelo visual genera la descripcion inicial en ingles.
2. `LocalTranslator` traduce EN -> ES localmente con modelo configurable:
   - `opus_mt` (rapido)
   - `nllb` (mejor cobertura semantica, mas pesado)
3. Las metricas siempre se calculan sobre el texto final en espanol.

## 11. Deteccion de escenas en video

- Se muestrea el video a `sample_fps`.
- Se puede elegir detector con `scene_detector`:
  - `hsv`: usa histograma HSV 2D entre frame anterior y actual.
  - `clip`: usa distancia coseno entre embeddings visuales CLIP ViT-B/32.
  - `hybrid`: combina score HSV y score CLIP.
- Si CLIP no esta disponible localmente, el sistema hace fallback automatico a HSV.

## 12. Parametros configurables por usuario

| Parametro | Rango | Aplica a | Descripcion |
|---|---|---|---|
| `visual_model` | moondream2, llava-1.5-7b, qwen2-vl-2b | imagen + video | Modelo de vision a usar |
| `temperature` | 0.0 – 2.0 | LLaVA, Qwen2-VL | Aleatoriedad de la generacion (0 = determinista) |
| `max_tokens` | 16 – 1024 | LLaVA, Qwen2-VL | Limite maximo de tokens generados |
| `caption_length` | short / normal / long | todos | Longitud semantica de la descripcion |
| `scene_threshold` | 0.0 – 1.0 | solo video | Umbral de diferencia entre frames para nueva escena |
| `scene_detector` | hsv / clip / hybrid | solo video | Metodo de deteccion de escenas |
| `clip_threshold` | 0.0 – 1.0 | solo video | Umbral semantico para detector CLIP |
| `sample_fps` | 0.2 – 5.0 | solo video | Fotogramas por segundo que se analizan |

## 13. Modo totalmente offline

Para que funcione sin internet:

1. Ejecuta una vez `scripts/prepare_models.py` con internet.
2. Mantiene los modelos en `models/`.
3. Corre la app sin red.

No se hacen llamadas remotas durante inferencia/traduccion/evaluacion cuando los modelos estan en disco local.

## 15. Audiodescripcion (TTS)

### Backends disponibles

- **`system`**: Usa comando nativo `say` de macOS (rápido, sin modelos adicionales).
- **`coqui`**: Usa Coqui XTTS-v2 local (multiidioma, 17 idiomas soportados, offline).

### Coqui XTTS-v2

Modelo: [coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2) (~2.8 GB)

**Características:**
- 17 idiomas: es (español), en (inglés), fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh-cn, ja, hu, ko, hi
- Síntesis offline completamente (local_files_only=true)
- Voz por defecto de calidad natural
- Clonación de voz opcional (requiere audio de referencia ~6s)

**Variables en `.env`:**

```bash
AUDIO_BACKEND=coqui
COQUI_MODEL_PATH=models/xtts-v2
COQUI_LANGUAGE=es
COQUI_USE_GPU=false
MACOS_VOICE=Mónica
```

**Notas:**
- Si Coqui falla o no está disponible, fallback automático a `system`.
- COQUI_USE_GPU=false recomendado en macOS por estabilidad (CPU funciona bien).
- El modelo se descarga una sola vez a `models/xtts-v2/` y se reutiliza.

## 14. Nota tecnica: COMET en video y propuesta por segmento

- COMET requiere el triplete `src` (texto fuente en ingles), `mt` (traduccion al espanol) y `ref` (referencia en espanol).
- En el flujo actual de descripcion de video, el valor de COMET puede mostrarse como `-`/`—` porque no siempre se envia `source_text` al calculo global de metricas.
- En pruebas directas de `/api/evaluate` con `source_text`, COMET si se calcula correctamente.

### Propuesta guardada

Calcular COMET por segmento (escena) y mostrarlo junto a cada escena en la UI.

Requisitos para implementarlo:
- Conservar por escena tanto `description_en` (src) como `description_es` (mt).
- Contar con referencia segmentada por escena (`ref`) para que el score sea confiable.
- Extender DTOs, endpoint de video, render de tabla y exportes TXT/CSV con metrica por segmento.

Si no existe referencia segmentada, se recomienda mantener fallback visible (`-`) para evitar scores engañosos.
