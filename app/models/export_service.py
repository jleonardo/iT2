"""
Servicio de exportación de resultados a formato TXT.

Este módulo proporciona funcionalidad para convertir respuestas JSON
de los endpoints de descripción y comparación a reportes legibles en TXT.
"""

from __future__ import annotations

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
        ]
        return "\n".join(lines) + "\n"

    @staticmethod
    def format_image_description(response: ImageDescriptionResponse) -> str:
        """Formatea respuesta de descripción de imagen."""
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
            
            ExportService._format_header("FIN DEL REPORTE"),
        ]
        
        return "\n".join(parts)

    @staticmethod
    def format_video_description(response: VideoDescriptionResponse) -> str:
        """Formatea respuesta de descripción de video."""
        timestamp = datetime.now(timezone.utc).isoformat()
        
        # Construir sección de escenas
        scenes_text = ""
        for i, scene in enumerate(response.scenes, 1):
            scenes_text += f"\nESCENA {i} [{scene.timestamp} - {scene.timestamp_seconds:.2f}s]\n"
            scenes_text += f"{scene.description_es}\n"
        
        # Descripción consolidada
        consolidated_es = " ".join(scene.description_es for scene in response.scenes)
        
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
            
            ExportService._format_section("DESCRIPCIÓN CONSOLIDADA EN ESPAÑOL"),
            f"{consolidated_es}\n",
            
            ExportService._format_section("PARÁMETROS DE INFERENCIA"),
            f"Modelo visual:           {response.visual_model}",
            f"Backend visual:          {response.vision_backend}",
            f"Temperatura (implícita):  variable por escena",
            f"Máximo de tokens:         variable por escena",
            f"Modelo de traducción:     {response.translation_model}",
            f"Dispositivo de cómputo:   {response.compute_device}",
            f"Tiempo total de inferencia: {response.total_inference_seconds:.3f} segundos",
            "",
            
            ExportService._format_section("MÉTRICAS SEMÁNTICAS"),
            ExportService._format_metrics(response.metrics),
            
            ExportService._format_header("FIN DEL REPORTE"),
        ]
        
        return "\n".join(parts)

    @staticmethod
    def format_image_comparison(response: CompareImageResponse) -> str:
        """Formatea respuesta de comparación de imagen."""
        timestamp = datetime.now(timezone.utc).isoformat()
        
        # Construir sección de comparativas
        comparisons_text = ""
        for i, comp in enumerate(response.comparisons, 1):
            comparisons_text += ExportService._format_section(
                f"VARIANTE {i}: DESCRIPCIÓN {comp.length.upper()}"
            )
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
            f"Tipo: Comparación de Imagen con {len(response.comparisons)} variantes",
            
            comparisons_text,
            
            ExportService._format_section("PARÁMETROS GENERALES"),
            f"Modelo visual:           {response.visual_model}",
            f"Backend visual:          {response.vision_backend}",
            f"Modelo de traducción:     {response.translation_model}",
            f"Dispositivo de cómputo:   {response.compute_device}",
            "",
            
            ExportService._format_header("FIN DEL REPORTE"),
        ]
        
        return "\n".join(parts)

    @staticmethod
    def format_video_comparison(response: CompareVideoResponse) -> str:
        """Formatea respuesta de comparación de video."""
        timestamp = datetime.now(timezone.utc).isoformat()
        
        # Construir sección de comparativas
        comparisons_text = ""
        for i, comp in enumerate(response.comparisons, 1):
            comparisons_text += ExportService._format_section(
                f"VARIANTE {i}: DESCRIPCIÓN {comp.length.upper()}"
            )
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
        
        parts = [
            ExportService._format_header("REPORTE DE COMPARACIÓN DE VIDEO"),
            f"Generado: {timestamp}",
            f"Tipo: Comparación de Video con {len(response.comparisons)} variantes",
            f"Duración del video: {response.video_duration_seconds:.2f} segundos",
            
            comparisons_text,
            
            ExportService._format_section("PARÁMETROS GENERALES"),
            f"Modelo visual:           {response.visual_model}",
            f"Backend visual:          {response.vision_backend}",
            f"Modelo de traducción:     {response.translation_model}",
            f"Dispositivo de cómputo:   {response.compute_device}",
            f"Umbral de cambio:         {response.scene_threshold}",
            f"FPS de muestreo:          {response.sample_fps}",
            "",
            
            ExportService._format_header("FIN DEL REPORTE"),
        ]
        
        return "\n".join(parts)
