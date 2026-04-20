# Moondream2 Local API (MLX + FastAPI + CV)

Proyecto autocontenido con arquitectura MVC para describir imagenes y videos en espanol usando `vikhyatk/moondream2` en MLX, deteccion de escenas con OpenCV y evaluacion semantica (BERTScore + SeMaScore).

## 1. Caracteristicas

- Ejecucion local/offline despues de la descarga inicial de modelos.
- Inferencia de vision-lenguaje con MLX (Apple Silicon / memoria unificada).
- Descripcion de imagen JPG/PNG.
- Descripcion de video (max 60s) con deteccion de escenas por histogramas HSV.
- Traduccion local EN -> ES configurable (`opus_mt` o `nllb`).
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

El script hace:

1. Descarga `vikhyatk/moondream2`.
2. Convierte a formato MLX en `models/moondream2-mlx`.
3. Descarga modelos de traduccion:
   - `Helsinki-NLP/opus-mt-en-es`
   - `facebook/nllb-200-distilled-600M`
4. Descarga modelos para metricas:
   - `bert-base-multilingual-cased` (BERTScore)
   - `sentence-transformers/all-MiniLM-L6-v2` (SeMaScore)

Tambien puedes ejecutar conversion manual:

```bash
python scripts/convert_hf_to_mlx.py \
  --hf-path models/moondream2-hf \
  --mlx-path models/moondream2-mlx
```

Si ya tienes el checkpoint MLX convertido:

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

### Listar modelos de traduccion

```bash
curl http://localhost:8000/api/translation-models
```

### Describir imagen

```bash
curl -X POST http://localhost:8000/api/describe-image \
  -F "image=@/ruta/imagen.jpg" \
  -F "temperature=0.2" \
  -F "max_tokens=128" \
  -F "translation_model=opus_mt" \
  -F "reference_text=Una persona caminando por un parque"
```

### Describir video

```bash
curl -X POST http://localhost:8000/api/describe-video \
  -F "video=@/ruta/video.mp4" \
  -F "scene_threshold=0.35" \
  -F "sample_fps=1.0" \
  -F "temperature=0.2" \
  -F "max_tokens=128" \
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

## 8. Como se adapto Moondream2 a MLX

- La inferencia VLM se encapsula en `app/models/moondream_service.py`.
- El servicio exige backend `mlx` y carga checkpoint convertido desde `models/moondream2-mlx` usando `mlx-vlm`.
- El script `scripts/prepare_models.py` descarga el modelo HF y ejecuta conversion a MLX (`python -m mlx_vlm.convert ...`).
- Si cambia la CLI/version de `mlx-vlm`, ajusta ese comando segun la documentacion de tu version instalada.

## 9. Como se fuerza salida final en espanol

1. `Moondream2` genera descripcion inicial en ingles.
2. `LocalTranslator` traduce EN -> ES localmente con modelo configurable:
   - `opus_mt` (rapido)
   - `nllb` (mejor cobertura semantica, mas pesado)
3. Las metricas siempre se calculan sobre el texto final en espanol.

## 10. Deteccion de escenas en video

- Se muestrea el video a `sample_fps`.
- Se calcula histograma HSV 2D entre frame anterior y actual.
- Score de cambio: `1 - correlacion_histograma` (normalizado en [0, 1]).
- Si score >= `scene_threshold`, se inicia nueva escena y se describe ese frame.

## 11. Parametros configurables por usuario

- `temperature`
- `max_tokens`
- `scene_threshold` (0-1)
- `sample_fps`
- `translation_model`

## 12. Modo totalmente offline

Para que funcione sin internet:

1. Ejecuta una vez `scripts/prepare_models.py` con internet.
2. Mantiene los modelos en `models/`.
3. Corre la app sin red.

No se hacen llamadas remotas durante inferencia/traduccion/evaluacion cuando los modelos estan en disco local.
