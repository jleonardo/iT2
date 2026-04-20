from __future__ import annotations

import json
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image

from app.core.config import settings
from app.schemas.dtos import (
    CompareImageResponse,
    CompareVideoResponse,
    ComparisonEntry,
    EvaluateRequest,
    ImageDescriptionResponse,
    TranslationModelList,
    VideoComparisonEntry,
    VideoDescriptionResponse,
    VisionModelList,
)

router = APIRouter(prefix="/api", tags=["api"])
_LOG_FILE = settings.base_dir / "logs" / "inference_runs.jsonl"


def _save_upload_temp(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "").suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        data = upload.file.read()
        tmp.write(data)
        return Path(tmp.name)


def _upload_meta(upload: UploadFile) -> dict[str, Any]:
    return {
        "filename": upload.filename,
        "content_type": upload.content_type,
        "size": getattr(upload, "size", None),
    }


def _append_log(entry: dict[str, Any]) -> None:
    _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **entry,
    }
    with _LOG_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=True, default=str) + "\n")


def _safe_audio_url(services: Any, text: str, prefix: str) -> str | None:
    try:
        return services.audio.synthesize(text, prefix=prefix)
    except Exception:
        return None


def _count_person_mentions(text: str) -> int:
    lowered = text.lower()
    patterns = [
        r"\bperson\b",
        r"\bpeople\b",
        r"\bpersona\b",
        r"\bpersonas\b",
        r"\bhombre\b",
        r"\bmujer\b",
        r"\bnino\b",
        r"\bnina\b",
        r"\bgente\b",
    ]
    return sum(len(re.findall(p, lowered)) for p in patterns)


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/translation-models", response_model=TranslationModelList)
def translation_models(request: Request) -> TranslationModelList:
    services = request.app.state.services
    return TranslationModelList(models=services.translator.available_models())


@router.get("/vision-models", response_model=VisionModelList)
def vision_models(request: Request) -> VisionModelList:
    services = request.app.state.services
    return VisionModelList(models=services.moondream.available_models())


@router.post("/describe-image", response_model=ImageDescriptionResponse)
def describe_image(
    request: Request,
    image: UploadFile = File(...),
    temperature: float = Form(0.2, ge=0.0, le=2.0),
    max_tokens: int = Form(128, ge=16, le=1024),
    caption_length: str = Form("normal"),
    translation_model: str = Form("opus_mt"),
    visual_model: str = Form(settings.default_visual_model),
    compute_device: str = Form("mps"),
    reference_text: str | None = Form(default=None),
) -> ImageDescriptionResponse:
    request_info = {
        "endpoint": "/api/describe-image",
        "request": {
            "image": _upload_meta(image),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "caption_length": caption_length,
            "translation_model": translation_model,
            "visual_model": visual_model,
            "compute_device": compute_device,
            "reference_text": reference_text,
        },
    }

    if (image.content_type or "").lower() not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=400, detail="Solo se aceptan imagenes JPG o PNG.")
    if caption_length not in {"short", "normal", "long"}:
        raise HTTPException(status_code=400, detail="caption_length debe ser 'short', 'normal' o 'long'.")
    if compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")

    services = request.app.state.services
    if visual_model not in services.moondream.available_models():
        raise HTTPException(status_code=400, detail=f"visual_model no soportado: {visual_model}.")

    try:
        pil_image = Image.open(image.file)
        t0 = time.perf_counter()
        description_en = services.moondream.describe_image(
            pil_image,
            temperature=temperature,
            max_tokens=max_tokens,
            length=caption_length,
            model_name=visual_model,
        )
        inference_seconds = round(time.perf_counter() - t0, 3)
        vision_backend = services.moondream.backend_for_model(visual_model)
        description_es = services.translator.translate(description_en, model_name=translation_model)
        audio_url = _safe_audio_url(services, description_es, f"image-{caption_length}")

        metrics = None
        if reference_text:
            metrics = services.metrics.evaluate(description_es, reference_text, device=compute_device)

        response_model = ImageDescriptionResponse(
            visual_model=visual_model,
            vision_backend=vision_backend,
            description_en=description_en,
            description_es=description_es,
            audio_url=audio_url,
            caption_length=caption_length,
            temperature=temperature,
            max_tokens=max_tokens,
            translation_model=translation_model,
            inference_seconds=inference_seconds,
            compute_device=compute_device,
            metrics=metrics,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/describe-video", response_model=VideoDescriptionResponse)
def describe_video(
    request: Request,
    video: UploadFile = File(...),
    temperature: float = Form(0.2, ge=0.0, le=2.0),
    max_tokens: int = Form(128, ge=16, le=1024),
    caption_length: str = Form("normal"),
    scene_threshold: float = Form(0.35, ge=0.0, le=1.0),
    sample_fps: float = Form(1.0, ge=0.2, le=5.0),
    translation_model: str = Form("opus_mt"),
    visual_model: str = Form(settings.default_visual_model),
    compute_device: str = Form("mps"),
    reference_text: str | None = Form(default=None),
) -> VideoDescriptionResponse:
    request_info = {
        "endpoint": "/api/describe-video",
        "request": {
            "video": _upload_meta(video),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "caption_length": caption_length,
            "scene_threshold": scene_threshold,
            "sample_fps": sample_fps,
            "translation_model": translation_model,
            "visual_model": visual_model,
            "compute_device": compute_device,
            "reference_text": reference_text,
        },
    }

    allowed = {"video/mp4", "video/quicktime", "video/x-msvideo", "video/x-matroska"}
    if (video.content_type or "").lower() not in allowed:
        raise HTTPException(status_code=400, detail="Formato de video no soportado.")
    if compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")

    services = request.app.state.services
    if visual_model not in services.moondream.available_models():
        raise HTTPException(status_code=400, detail=f"visual_model no soportado: {visual_model}.")
    temp_path = _save_upload_temp(video)

    t0 = time.perf_counter()
    try:
        result = services.video.describe_video(
            video_path=str(temp_path),
            scene_threshold=scene_threshold,
            sample_fps=sample_fps,
            temperature=temperature,
            max_tokens=max_tokens,
            caption_length=caption_length,
            translation_model=translation_model,
            visual_model=visual_model,
        )
        total_inference_seconds = round(time.perf_counter() - t0, 3)
        vision_backend = services.moondream.backend_for_model(visual_model)

        metrics = None
        if reference_text:
            generated_video_text = " ".join(scene.description_es for scene in result.scenes)
            metrics = services.metrics.evaluate(generated_video_text, reference_text, device=compute_device)
        else:
            generated_video_text = " ".join(scene.description_es for scene in result.scenes)

        audio_url = _safe_audio_url(services, generated_video_text, f"video-{caption_length}")

        response_model = VideoDescriptionResponse(
            visual_model=visual_model,
            vision_backend=vision_backend,
            video_duration_seconds=result.duration_seconds,
            scene_count=len(result.scenes),
            scenes=result.scenes,
            audio_url=audio_url,
            caption_length=caption_length,
            translation_model=translation_model,
            scene_threshold=scene_threshold,
            sample_fps=sample_fps,
            total_inference_seconds=total_inference_seconds,
            compute_device=compute_device,
            metrics=metrics,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except ValueError as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        temp_path.unlink(missing_ok=True)


@router.post("/evaluate")
def evaluate(request: Request, payload: EvaluateRequest):
    services = request.app.state.services
    return services.metrics.evaluate(payload.generated_text, payload.reference_text)


_EN_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "of", "and", "or", "but", "with", "this", "that",
    "these", "those", "it", "its", "has", "have", "had", "to", "for",
    "by", "from", "as", "into", "about", "above", "below", "between",
    "through", "also", "which", "who", "what", "there", "their", "they",
    "can", "could", "would", "should", "may", "might", "appears", "seems",
    "visible", "shown", "showing", "appears", "image", "photo", "picture",
})


def _count_content_words(text: str) -> int:
    tokens = {w.strip(".,;:!?\"'()[]") for w in text.lower().split()}
    return len({w for w in tokens if len(w) > 3 and w not in _EN_STOPWORDS})


def _parse_lengths(lengths_str: str) -> list[str]:
    valid = {"short", "normal", "long"}
    parsed = [item.strip() for item in lengths_str.split(",") if item.strip() in valid]
    return parsed or ["short", "normal", "long"]


@router.post("/compare-image", response_model=CompareImageResponse)
def compare_image(
    request: Request,
    image: UploadFile = File(...),
    temperature: float = Form(0.2, ge=0.0, le=2.0),
    max_tokens: int = Form(128, ge=16, le=1024),
    translation_model: str = Form("opus_mt"),
    visual_model: str = Form(settings.default_visual_model),
    compute_device: str = Form("mps"),
    reference_text: str | None = Form(default=None),
    lengths: str = Form("short,normal,long"),
) -> CompareImageResponse:
    request_info = {
        "endpoint": "/api/compare-image",
        "request": {
            "image": _upload_meta(image),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "translation_model": translation_model,
            "visual_model": visual_model,
            "compute_device": compute_device,
            "reference_text": reference_text,
            "lengths": lengths,
        },
    }

    if (image.content_type or "").lower() not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=400, detail="Solo se aceptan imagenes JPG o PNG.")
    if compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")

    services = request.app.state.services
    if visual_model not in services.moondream.available_models():
        raise HTTPException(status_code=400, detail=f"visual_model no soportado: {visual_model}.")

    try:
        pil_image = Image.open(image.file).convert("RGB")
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=400, detail=f"No se pudo abrir la imagen: {exc}") from exc

    persons_detected = services.moondream.detect_objects_with_model(pil_image, "person", model_name=visual_model)
    vision_backend = services.moondream.backend_for_model(visual_model)

    comparisons: list[ComparisonEntry] = []
    try:
        for length in _parse_lengths(lengths):
            t0 = time.perf_counter()
            desc_en = services.moondream.describe_image(
                pil_image,
                temperature=temperature,
                max_tokens=max_tokens,
                length=length,
                model_name=visual_model,
            )
            inference_seconds = round(time.perf_counter() - t0, 3)
            desc_es = services.translator.translate(desc_en, model_name=translation_model)
            audio_url = _safe_audio_url(services, desc_es, f"compare-image-{length}")

            metrics = None
            if reference_text:
                metrics = services.metrics.evaluate(desc_es, reference_text, device=compute_device)

            comparisons.append(
                ComparisonEntry(
                    length=length,
                    description_en=desc_en,
                    description_es=desc_es,
                    audio_url=audio_url,
                    inference_seconds=inference_seconds,
                    word_count=len(desc_en.split()),
                    persons_detected=persons_detected,
                    objects_detected=_count_content_words(desc_en),
                    metrics=metrics,
                )
            )

        response_model = CompareImageResponse(
            visual_model=visual_model,
            vision_backend=vision_backend,
            comparisons=comparisons,
            translation_model=translation_model,
            compute_device=compute_device,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/compare-video", response_model=CompareVideoResponse)
def compare_video(
    request: Request,
    video: UploadFile = File(...),
    temperature: float = Form(0.2, ge=0.0, le=2.0),
    max_tokens: int = Form(128, ge=16, le=1024),
    scene_threshold: float = Form(0.35, ge=0.0, le=1.0),
    sample_fps: float = Form(1.0, ge=0.2, le=5.0),
    translation_model: str = Form("opus_mt"),
    visual_model: str = Form(settings.default_visual_model),
    compute_device: str = Form("mps"),
    reference_text: str | None = Form(default=None),
    lengths: str = Form("short,normal,long"),
) -> CompareVideoResponse:
    request_info = {
        "endpoint": "/api/compare-video",
        "request": {
            "video": _upload_meta(video),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "scene_threshold": scene_threshold,
            "sample_fps": sample_fps,
            "translation_model": translation_model,
            "visual_model": visual_model,
            "compute_device": compute_device,
            "reference_text": reference_text,
            "lengths": lengths,
        },
    }

    allowed = {"video/mp4", "video/quicktime", "video/x-msvideo", "video/x-matroska"}
    if (video.content_type or "").lower() not in allowed:
        raise HTTPException(status_code=400, detail="Formato de video no soportado.")
    if compute_device not in {"mps", "cpu"}:
        raise HTTPException(status_code=400, detail="compute_device debe ser 'mps' o 'cpu'.")

    services = request.app.state.services
    if visual_model not in services.moondream.available_models():
        raise HTTPException(status_code=400, detail=f"visual_model no soportado: {visual_model}.")
    temp_path = _save_upload_temp(video)
    comparisons: list[VideoComparisonEntry] = []
    video_duration_seconds = 0.0
    vision_backend = services.moondream.backend_for_model(visual_model)

    try:
        for length in _parse_lengths(lengths):
            t0 = time.perf_counter()
            result = services.video.describe_video(
                video_path=str(temp_path),
                scene_threshold=scene_threshold,
                sample_fps=sample_fps,
                temperature=temperature,
                max_tokens=max_tokens,
                caption_length=length,
                translation_model=translation_model,
                visual_model=visual_model,
            )
            inference_seconds = round(time.perf_counter() - t0, 3)
            video_duration_seconds = result.duration_seconds
            aggregated_es = " ".join(scene.description_es for scene in result.scenes)
            audio_url = _safe_audio_url(services, aggregated_es, f"compare-video-{length}")

            metrics = None
            if reference_text:
                metrics = services.metrics.evaluate(aggregated_es, reference_text, device=compute_device)

            comparisons.append(
                VideoComparisonEntry(
                    length=length,
                    scene_count=len(result.scenes),
                    description_es=aggregated_es,
                    audio_url=audio_url,
                    inference_seconds=inference_seconds,
                    word_count=len(aggregated_es.split()),
                    persons_detected=_count_person_mentions(aggregated_es),
                    objects_detected=_count_content_words(aggregated_es),
                    metrics=metrics,
                )
            )

        response_model = CompareVideoResponse(
            visual_model=visual_model,
            vision_backend=vision_backend,
            video_duration_seconds=video_duration_seconds,
            comparisons=comparisons,
            translation_model=translation_model,
            compute_device=compute_device,
            scene_threshold=scene_threshold,
            sample_fps=sample_fps,
        )
        _append_log({**request_info, "status": "ok", "response": response_model.model_dump()})
        return response_model
    except ValueError as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        _append_log({**request_info, "status": "error", "error": str(exc)})
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        temp_path.unlink(missing_ok=True)


@router.post("/export/image-description")
def export_image_description(
    request: Request,
    response_data: ImageDescriptionResponse,
) -> dict[str, str]:
    """
    Exporta una descripción de imagen a formato TXT.
    
    Recibe la respuesta de /describe-image y retorna un reporte formateado
    con el contenido completo para descargar.
    """
    services = request.app.state.services
    txt_content = services.export.format_image_description(response_data)
    
    return {
        "report": txt_content,
        "filename": f"image_description_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.txt",
    }


@router.post("/export/video-description")
def export_video_description(
    request: Request,
    response_data: VideoDescriptionResponse,
) -> dict[str, str]:
    """
    Exporta una descripción de video a formato TXT.
    
    Recibe la respuesta de /describe-video y retorna un reporte formateado
    con el contenido completo para descargar.
    """
    services = request.app.state.services
    txt_content = services.export.format_video_description(response_data)
    
    return {
        "report": txt_content,
        "filename": f"video_description_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.txt",
    }


@router.post("/export/image-comparison")
def export_image_comparison(
    request: Request,
    response_data: CompareImageResponse,
) -> dict[str, str]:
    """
    Exporta una comparación de imagen a formato TXT.
    
    Recibe la respuesta de /compare-image y retorna un reporte formateado
    con el contenido completo para descargar.
    """
    services = request.app.state.services
    txt_content = services.export.format_image_comparison(response_data)
    
    return {
        "report": txt_content,
        "filename": f"image_comparison_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.txt",
    }


@router.post("/export/video-comparison")
def export_video_comparison(
    request: Request,
    response_data: CompareVideoResponse,
) -> dict[str, str]:
    """
    Exporta una comparación de video a formato TXT.
    
    Recibe la respuesta de /compare-video y retorna un reporte formateado
    con el contenido completo para descargar.
    """
    services = request.app.state.services
    txt_content = services.export.format_video_comparison(response_data)
    
    return {
        "report": txt_content,
        "filename": f"video_comparison_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.txt",
    }
