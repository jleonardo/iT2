"""
Servicio de exportación de resultados a formato TXT.

Este módulo proporciona funcionalidad para convertir respuestas JSON
de los endpoints de descripción y comparación a reportes legibles en TXT.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any

from app.schemas.dtos import (
    CompareImageResponse,
    CompareVideoResponse,
    ImageDescriptionResponse,
    VideoDescriptionResponse,
)


class ExportService:
    """Servicio para exportar resultados de inferencia a reportes TXT."""

    @staticmethod
    def _normalize_export_format(format: str) -> str:
        fmt = (format or "txt").strip().lower()
        if fmt not in {"txt", "csv"}:
            raise ValueError("Formato de exportación no soportado. Usa 'txt' o 'csv'.")
        return fmt

    @staticmethod
    def _build_export_result(content: str, format: str) -> tuple[str, str, str]:
        if format == "csv":
            return content, "csv", "text/csv;charset=utf-8"
        return content, "txt", "text/plain;charset=utf-8"

    @staticmethod
    def _json_block(payload: Any) -> str:
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @staticmethod
    def _json_inline(payload: Any) -> str:
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _csv_to_string(rows: list[list[Any]]) -> str:
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerows(rows)
        return buffer.getvalue()

    @staticmethod
    def _format_header(title: str) -> str:
        """Crea encabezado con formato decorativo."""
        sep = "═" * 67
        return f"\n{sep}\n{title.center(67)}\n{sep}\n"

    @staticmethod
    def _format_section(title: str) -> str:
        """Crea encabezado de sección."""
        sep = "─" * 67
        return f"\n{sep}\n{title}\n{sep}\n"

    @staticmethod
    def _format_metrics(metrics: Any) -> str:
        """Formatea métricas en bloque legible."""
        if not metrics:
            return "No disponibles\n"
        
        lines = [
            f"BERTScore Precision:      {metrics.bertscore_precision:.4f}",
            f"BERTScore Recall:         {metrics.bertscore_recall:.4f}",
            f"BERTScore F1:             {metrics.bertscore_f1:.4f}",
            f"SemanticScore:            {metrics.semascore:.4f}",
            f"COMET:                    {metrics.comet_score:.4f}" if metrics.comet_score is not None else "COMET:                    No disponible",
        ]
        return "\n".join(lines) + "\n"

    @staticmethod
    def _append_context_txt(parts: list[str], export_context: dict[str, Any] | None) -> None:
        if not export_context:
            return
        parts.extend(
            [
                ExportService._format_section("CONTEXTO DE PRUEBA"),
                ExportService._json_block(export_context),
            ]
        )

    @staticmethod
    def format_image_description(
        response: ImageDescriptionResponse,
        format: str = "txt",
        export_context: dict[str, Any] | None = None,
    ) -> tuple[str, str, str]:
        """Formatea respuesta de descripción de imagen."""
        fmt = ExportService._normalize_export_format(format)
        payload = response.model_dump()

        if fmt == "csv":
            rows = [
                ["field", "value"],
                ["visual_model", response.visual_model],
                ["vision_backend", response.vision_backend],
                ["caption_length", response.caption_length],
                ["temperature", response.temperature],
                ["max_tokens", response.max_tokens],
                ["translation_model", response.translation_model],
                ["compute_device", response.compute_device],
                ["inference_seconds", response.inference_seconds],
                ["description_en", response.description_en],
                ["description_es", response.description_es],
                ["audio_url", response.audio_url or ""],
            ]
            if response.metrics:
                rows.extend(
                    [
                        ["metrics.bertscore_precision", response.metrics.bertscore_precision],
                        ["metrics.bertscore_recall", response.metrics.bertscore_recall],
                        ["metrics.bertscore_f1", response.metrics.bertscore_f1],
                        ["metrics.semascore", response.metrics.semascore],
                        ["metrics.comet_score", response.metrics.comet_score],
                    ]
                )
            if export_context:
                rows.append(["export_context", ExportService._json_inline(export_context)])
            rows.append(["raw_json", json.dumps(payload, ensure_ascii=False)])
            return ExportService._build_export_result(ExportService._csv_to_string(rows), fmt)

        timestamp = datetime.now(timezone.utc).isoformat()
        
        parts = [
            ExportService._format_header("REPORTE DE DESCRIPCIÓN DE IMAGEN"),
            f"Generado: {timestamp}",
            f"Tipo: Descripción de Imagen",
            f"Longitud: {response.caption_length}",
            
            ExportService._format_section("DESCRIPCIÓN EN INGLÉS"),
            f"{response.description_en}\n",
            
            ExportService._format_section("DESCRIPCIÓN EN ESPAÑOL"),
            f"{response.description_es}\n",
            
            ExportService._format_section("PARÁMETROS DE INFERENCIA"),
            f"Modelo visual:           {response.visual_model}",
            f"Backend visual:          {response.vision_backend}",
            f"Temperatura:              {response.temperature}",
            f"Máximo de tokens:         {response.max_tokens}",
            f"Modelo de traducción:     {response.translation_model}",
            f"Dispositivo de cómputo:   {response.compute_device}",
            f"Tiempo de inferencia:     {response.inference_seconds:.3f} segundos",
            "",
            
            ExportService._format_section("MÉTRICAS SEMÁNTICAS"),
            ExportService._format_metrics(response.metrics),

            ExportService._format_section("CONTEXTO DE PRUEBA"),
            ExportService._json_block(export_context) if export_context else "No disponible",

            ExportService._format_section("JSON COMPLETO"),
            ExportService._json_block(payload),
            
            ExportService._format_header("FIN DEL REPORTE"),
        ]

        return ExportService._build_export_result("\n".join(parts), fmt)

    @staticmethod
    def format_video_description(
        response: VideoDescriptionResponse,
        format: str = "txt",
        export_context: dict[str, Any] | None = None,
    ) -> tuple[str, str, str]:
        """Formatea respuesta de descripción de video."""
        fmt = ExportService._normalize_export_format(format)
        payload = response.model_dump()

        if fmt == "csv":
            rows = [["row_type", "index", "field", "value"]]
            rows.extend(
                [
                    ["summary", "", "visual_model", response.visual_model],
                    ["summary", "", "vision_backend", response.vision_backend],
                    ["summary", "", "video_duration_seconds", response.video_duration_seconds],
                    ["summary", "", "scene_count", response.scene_count],
                    ["summary", "", "caption_length", response.caption_length],
                    ["summary", "", "temperature", response.temperature],
                    ["summary", "", "max_tokens", response.max_tokens],
                    ["summary", "", "translation_model", response.translation_model],
                    ["summary", "", "scene_threshold", response.scene_threshold],
                    ["summary", "", "scene_detector", response.scene_detector],
                    ["summary", "", "clip_threshold", response.clip_threshold],
                    ["summary", "", "sample_fps", response.sample_fps],
                    ["summary", "", "summary_model", response.summary_model],
                    ["summary", "", "summary_backend", response.summary_backend],
                    ["summary", "", "summary_temperature", response.summary_temperature],
                    ["summary", "", "summary_max_tokens", response.summary_max_tokens],
                    ["summary", "", "final_summary_es", response.final_summary_es],
                    ["summary", "", "total_inference_seconds", response.total_inference_seconds],
                    ["summary", "", "compute_device", response.compute_device],
                    ["summary", "", "audio_url", response.audio_url or ""],
                ]
            )
            for idx, scene in enumerate(response.scenes, start=1):
                rows.extend(
                    [
                        ["scene", idx, "timestamp", scene.timestamp],
                        ["scene", idx, "timestamp_seconds", scene.timestamp_seconds],
                        ["scene", idx, "description_es", scene.description_es],
                    ]
                )
            if response.metrics:
                rows.extend(
                    [
                        ["metrics", "", "bertscore_precision", response.metrics.bertscore_precision],
                        ["metrics", "", "bertscore_recall", response.metrics.bertscore_recall],
                        ["metrics", "", "bertscore_f1", response.metrics.bertscore_f1],
                        ["metrics", "", "semascore", response.metrics.semascore],
                        ["metrics", "", "comet_score", response.metrics.comet_score],
                    ]
                )
            if export_context:
                rows.append(["context", "", "export_context", ExportService._json_inline(export_context)])
            rows.append(["raw", "", "raw_json", json.dumps(payload, ensure_ascii=False)])
            return ExportService._build_export_result(ExportService._csv_to_string(rows), fmt)

        timestamp = datetime.now(timezone.utc).isoformat()
        
        # Construir sección de escenas
        scenes_text = ""
        for i, scene in enumerate(response.scenes, 1):
            scenes_text += f"\nESCENA {i} [{scene.timestamp} - {scene.timestamp_seconds:.2f}s]\n"
            scenes_text += f"{scene.description_es}\n"
        
        parts = [
            ExportService._format_header("REPORTE DE DESCRIPCIÓN DE VIDEO"),
            f"Generado: {timestamp}",
            f"Tipo: Descripción de Video",
            f"Longitud: {response.caption_length}",
            
            ExportService._format_section("INFORMACIÓN DEL VIDEO"),
            f"Duración:                 {response.video_duration_seconds:.2f} segundos",
            f"Número de escenas:        {response.scene_count}",
            f"Umbral de cambio:         {response.scene_threshold}",
            f"FPS de muestreo:          {response.sample_fps}",
            "",
            
            ExportService._format_section("DESCRIPCIÓN POR ESCENA"),
            scenes_text,
            
            ExportService._format_section("RESUMEN FINAL EN ESPAÑOL"),
            f"{response.final_summary_es}\n",
            
            ExportService._format_section("PARÁMETROS DE INFERENCIA"),
            f"Modelo visual:           {response.visual_model}",
            f"Backend visual:          {response.vision_backend}",
            f"Temperatura:             {response.temperature}",
            f"Máximo de tokens:        {response.max_tokens}",
            f"Modelo de traducción:     {response.translation_model}",
            f"Dispositivo de cómputo:   {response.compute_device}",
            f"Umbral de escena:         {response.scene_threshold}",
            f"Detector de escena:       {response.scene_detector}",
            f"Umbral CLIP:              {response.clip_threshold}",
            f"FPS de muestreo:          {response.sample_fps}",
            f"Modelo de resumen final:  {response.summary_model}",
            f"Backend resumen final:    {response.summary_backend}",
            f"Temperatura resumen:      {response.summary_temperature}",
            f"Max tokens resumen:       {response.summary_max_tokens}",
            f"Tiempo total de inferencia: {response.total_inference_seconds:.3f} segundos",
            "",
            
            ExportService._format_section("MÉTRICAS SEMÁNTICAS"),
            ExportService._format_metrics(response.metrics),

            ExportService._format_section("CONTEXTO DE PRUEBA"),
            ExportService._json_block(export_context) if export_context else "No disponible",

            ExportService._format_section("JSON COMPLETO"),
            ExportService._json_block(payload),
            
            ExportService._format_header("FIN DEL REPORTE"),
        ]

        return ExportService._build_export_result("\n".join(parts), fmt)

    @staticmethod
    def format_image_comparison(
        response: CompareImageResponse,
        format: str = "txt",
        export_context: dict[str, Any] | None = None,
    ) -> tuple[str, str, str]:
        """Formatea respuesta de comparación de imagen."""
        fmt = ExportService._normalize_export_format(format)
        payload = response.model_dump()

        if fmt == "csv":
            rows = [[
                "model",
                "vision_backend",
                "length",
                "description_en",
                "description_es",
                "inference_seconds",
                "word_count",
                "persons_detected",
                "objects_detected",
                "audio_url",
                "bertscore_precision",
                "bertscore_recall",
                "bertscore_f1",
                "semascore",
                "comet_score",
                "translation_model",
                "compute_device",
                "temperature",
                "max_tokens",
            ]]
            for model_group in response.models:
                for comp in model_group.comparisons:
                    rows.append([
                        model_group.visual_model,
                        model_group.vision_backend,
                        comp.length,
                        comp.description_en,
                        comp.description_es,
                        comp.inference_seconds,
                        comp.word_count,
                        comp.persons_detected,
                        comp.objects_detected,
                        comp.audio_url or "",
                        comp.metrics.bertscore_precision if comp.metrics else "",
                        comp.metrics.bertscore_recall if comp.metrics else "",
                        comp.metrics.bertscore_f1 if comp.metrics else "",
                        comp.metrics.semascore if comp.metrics else "",
                        comp.metrics.comet_score if comp.metrics else "",
                        response.translation_model,
                        response.compute_device,
                        response.temperature,
                        response.max_tokens,
                    ])
            if export_context:
                rows.append(["export_context", "", "", ExportService._json_inline(export_context), "", "", "", "", "", "", "", "", "", "", "", "", ""])
            rows.append(["raw_json", "", "", json.dumps(payload, ensure_ascii=False), "", "", "", "", "", "", "", "", "", "", "", "", ""])
            return ExportService._build_export_result(ExportService._csv_to_string(rows), fmt)

        timestamp = datetime.now(timezone.utc).isoformat()

        comparisons_text = ""
        for model_idx, model_group in enumerate(response.models, 1):
            comparisons_text += ExportService._format_section(
                f"MODELO {model_idx}: {model_group.visual_model} ({model_group.vision_backend})"
            )
            for i, comp in enumerate(model_group.comparisons, 1):
                comparisons_text += f"\nVariante {i} - Longitud {comp.length.upper()}\n"
                comparisons_text += f"EN: {comp.description_en}\n"
                comparisons_text += f"ES: {comp.description_es}\n\n"
                comparisons_text += f"Palabras:                 {comp.word_count}\n"
                comparisons_text += f"Personas detectadas:      {comp.persons_detected}\n"
                comparisons_text += f"Objetos detectados:       {comp.objects_detected}\n"
                comparisons_text += f"Tiempo de inferencia:     {comp.inference_seconds:.3f} segundos\n"
                comparisons_text += "\nMétricas:\n"
                if comp.metrics:
                    metrics_lines = ExportService._format_metrics(comp.metrics).strip().split("\n")
                    for line in metrics_lines:
                        comparisons_text += f"  - {line}\n"
                else:
                    comparisons_text += "  - No disponibles\n"
        
        parts = [
            ExportService._format_header("REPORTE DE COMPARACIÓN DE IMAGEN"),
            f"Generado: {timestamp}",
            f"Tipo: Comparación de Imagen con {len(response.models)} modelos",
            f"Longitudes: {', '.join(response.lengths)}",
            
            comparisons_text,
            
            ExportService._format_section("PARÁMETROS GENERALES"),
            f"Modelo de traducción:     {response.translation_model}",
            f"Dispositivo de cómputo:   {response.compute_device}",
            f"Temperatura:              {response.temperature}",
            f"Máximo de tokens:         {response.max_tokens}",
            "",

            ExportService._format_section("CONTEXTO DE PRUEBA"),
            ExportService._json_block(export_context) if export_context else "No disponible",

            ExportService._format_section("JSON COMPLETO"),
            ExportService._json_block(payload),
            
            ExportService._format_header("FIN DEL REPORTE"),
        ]

        return ExportService._build_export_result("\n".join(parts), fmt)

    @staticmethod
    def format_video_comparison(
        response: CompareVideoResponse,
        format: str = "txt",
        export_context: dict[str, Any] | None = None,
    ) -> tuple[str, str, str]:
        """Formatea respuesta de comparación de video."""
        fmt = ExportService._normalize_export_format(format)
        payload = response.model_dump()

        if fmt == "csv":
            rows = [[
                "model",
                "vision_backend",
                "length",
                "scene_count",
                "description_es",
                "inference_seconds",
                "word_count",
                "persons_detected",
                "objects_detected",
                "audio_url",
                "bertscore_precision",
                "bertscore_recall",
                "bertscore_f1",
                "semascore",
                "comet_score",
                "video_duration_seconds",
                "scene_threshold",
                "sample_fps",
                "translation_model",
                "compute_device",
                "temperature",
                "max_tokens",
                "scene_detector",
                "clip_threshold",
                "summary_model",
                "summary_temperature",
                "summary_max_tokens",
                "summary_backend",
            ]]
            for model_group in response.models:
                for comp in model_group.comparisons:
                    rows.append([
                        model_group.visual_model,
                        model_group.vision_backend,
                        comp.length,
                        comp.scene_count,
                        comp.description_es,
                        comp.inference_seconds,
                        comp.word_count,
                        comp.persons_detected,
                        comp.objects_detected,
                        comp.audio_url or "",
                        comp.metrics.bertscore_precision if comp.metrics else "",
                        comp.metrics.bertscore_recall if comp.metrics else "",
                        comp.metrics.bertscore_f1 if comp.metrics else "",
                        comp.metrics.semascore if comp.metrics else "",
                        comp.metrics.comet_score if comp.metrics else "",
                        response.video_duration_seconds,
                        response.scene_threshold,
                        response.sample_fps,
                        response.translation_model,
                        response.compute_device,
                        response.temperature,
                        response.max_tokens,
                        response.scene_detector,
                        response.clip_threshold,
                        response.summary_model,
                        response.summary_temperature,
                        response.summary_max_tokens,
                        comp.summary_backend,
                    ])
                    for scene in comp.scenes:
                        rows.append([
                            model_group.visual_model,
                            model_group.vision_backend,
                            f"{comp.length}:scene",
                            comp.scene_count,
                            f"[{scene.timestamp}] {scene.description_es}",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            "",
                            response.video_duration_seconds,
                            response.scene_threshold,
                            response.sample_fps,
                            response.translation_model,
                            response.compute_device,
                            response.temperature,
                            response.max_tokens,
                            response.scene_detector,
                            response.clip_threshold,
                            response.summary_model,
                            response.summary_temperature,
                            response.summary_max_tokens,
                            comp.summary_backend,
                        ])
            if export_context:
                rows.append(["export_context", "", "", "", ExportService._json_inline(export_context), "", "", "", "", "", "", "", "", "", "", "", "", "", ""])
            rows.append(["raw_json", "", "", "", json.dumps(payload, ensure_ascii=False), "", "", "", "", "", "", "", "", "", "", "", "", "", ""])
            return ExportService._build_export_result(ExportService._csv_to_string(rows), fmt)

        timestamp = datetime.now(timezone.utc).isoformat()
        
        comparisons_text = ""
        for model_idx, model_group in enumerate(response.models, 1):
            comparisons_text += ExportService._format_section(
                f"MODELO {model_idx}: {model_group.visual_model} ({model_group.vision_backend})"
            )
            for i, comp in enumerate(model_group.comparisons, 1):
                comparisons_text += f"\nVariante {i} - Longitud {comp.length.upper()}\n"
                comparisons_text += f"ES: {comp.description_es}\n\n"
                comparisons_text += f"Escenas:                  {comp.scene_count}\n"
                comparisons_text += f"Palabras:                 {comp.word_count}\n"
                comparisons_text += f"Personas detectadas:      {comp.persons_detected}\n"
                comparisons_text += f"Objetos detectados:       {comp.objects_detected}\n"
                comparisons_text += f"Tiempo de inferencia:     {comp.inference_seconds:.3f} segundos\n"
                comparisons_text += "\nMétricas:\n"

                if comp.metrics:
                    metrics_lines = ExportService._format_metrics(comp.metrics).strip().split("\n")
                    for line in metrics_lines:
                        comparisons_text += f"  - {line}\n"
                else:
                    comparisons_text += "  - No disponibles\n"

                if comp.scenes:
                    comparisons_text += "\nDetalle por escena:\n"
                    for scene_idx, scene in enumerate(comp.scenes, 1):
                        comparisons_text += f"  [{scene_idx}] {scene.timestamp} ({scene.timestamp_seconds:.2f}s): {scene.description_es}\n"
        
        parts = [
            ExportService._format_header("REPORTE DE COMPARACIÓN DE VIDEO"),
            f"Generado: {timestamp}",
            f"Tipo: Comparación de Video con {len(response.models)} modelos",
            f"Longitudes: {', '.join(response.lengths)}",
            f"Duración del video: {response.video_duration_seconds:.2f} segundos",
            
            comparisons_text,
            
            ExportService._format_section("PARÁMETROS GENERALES"),
            f"Modelo de traducción:     {response.translation_model}",
            f"Dispositivo de cómputo:   {response.compute_device}",
            f"Temperatura:              {response.temperature}",
            f"Máximo de tokens:         {response.max_tokens}",
            f"Umbral de cambio:         {response.scene_threshold}",
            f"Detector de escena:       {response.scene_detector}",
            f"Umbral CLIP:              {response.clip_threshold}",
            f"FPS de muestreo:          {response.sample_fps}",
            f"Modelo de resumen final:  {response.summary_model}",
            f"Temperatura resumen:      {response.summary_temperature}",
            f"Max tokens resumen:       {response.summary_max_tokens}",
            "",

            ExportService._format_section("CONTEXTO DE PRUEBA"),
            ExportService._json_block(export_context) if export_context else "No disponible",

            ExportService._format_section("JSON COMPLETO"),
            ExportService._json_block(payload),
            
            ExportService._format_header("FIN DEL REPORTE"),
        ]

        return ExportService._build_export_result("\n".join(parts), fmt)
