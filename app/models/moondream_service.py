from __future__ import annotations

import importlib
import gc
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from app.core.config import Settings


class MoonDreamService:
    """Runs vision-language inference for Moondream2 and LLaVA 1.5 7B."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._loaded: dict[str, dict[str, Any]] = {}

    def available_models(self) -> list[str]:
        return ["moondream2", "llava-1.5-7b", "qwen2-vl-2b", "qwen2.5-vl-3b"]

    def unload_model(self, model_name: str) -> None:
        slot = self._loaded.pop(model_name, None)
        if slot is None:
            return
        slot.clear()
        gc.collect()
        if torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    def _repo_id_for(self, model_name: str) -> str:
        if model_name == "moondream2":
            return "vikhyatk/moondream2"
        if model_name == "llava-1.5-7b":
            # HF-compatible LLaVA checkpoint for transformers multimodal loaders.
            return "llava-hf/llava-1.5-7b-hf"
        if model_name == "qwen2-vl-2b":
            return "Qwen/Qwen2-VL-2B-Instruct"
        if model_name == "qwen2.5-vl-3b":
            return "Qwen/Qwen2.5-VL-3B-Instruct"
        raise RuntimeError(f"Modelo visual no soportado: {model_name}")

    def _install_dep_if_allowed(self, import_name: str, package_name: str) -> bool:
        if importlib.util.find_spec(import_name) is not None:
            return True
        if not self.settings.auto_install_missing_deps:
            return False

        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", package_name],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            return importlib.util.find_spec(import_name) is not None
        except Exception:
            return False

    def _ensure_hf_model_downloaded(self, model_name: str, hf_path: Path) -> None:
        if hf_path.exists():
            return

        if not self.settings.auto_download_models:
            return

        if not self._install_dep_if_allowed("huggingface_hub", "huggingface-hub"):
            raise RuntimeError(
                "No se encontro huggingface_hub para descargar automaticamente el modelo. "
                "Instala dependencias o ejecuta scripts/prepare_models.py manualmente."
            )

        from huggingface_hub import snapshot_download

        hf_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=self._repo_id_for(model_name),
            local_dir=str(hf_path),
            local_dir_use_symlinks=False,
        )

    def _refresh_hf_model_download(self, model_name: str, hf_path: Path) -> None:
        if not self.settings.auto_download_models:
            return

        if not self._install_dep_if_allowed("huggingface_hub", "huggingface-hub"):
            return

        from huggingface_hub import snapshot_download

        if hf_path.exists():
            shutil.rmtree(hf_path, ignore_errors=True)
        hf_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=self._repo_id_for(model_name),
            local_dir=str(hf_path),
            local_dir_use_symlinks=False,
        )

    def _model_paths(self, model_name: str) -> tuple[Path, Path]:
        if model_name == "moondream2":
            return self.settings.moondream_mlx_path, self.settings.moondream_hf_path
        if model_name == "llava-1.5-7b":
            return self.settings.llava_mlx_path, self.settings.llava_hf_path
        if model_name == "qwen2-vl-2b":
            return self.settings.qwen2_vl_mlx_path, self.settings.qwen2_vl_hf_path
        if model_name == "qwen2.5-vl-3b":
            return self.settings.qwen25_vl_3b_mlx_path, self.settings.qwen25_vl_3b_hf_path
        raise RuntimeError(f"Modelo visual no soportado: {model_name}")

    def _load_model(self, model_name: str) -> None:
        if model_name in self._loaded:
            return

        preferred_backend = self.settings.model_backend.lower().strip()

        # LLaVA 1.5 7B is forced to transformers on CPU to avoid MPS OOM in Apple Silicon.
        if model_name == "llava-1.5-7b":
            preferred_backend = "transformers"

        # Qwen2-VL starts in transformers mode first for stable MPS rollout.
        if model_name in {"qwen2-vl-2b", "qwen2.5-vl-3b"}:
            preferred_backend = "transformers"

        if preferred_backend not in {"auto", "mlx", "transformers"}:
            raise RuntimeError(
                f"Backend no soportado: {self.settings.model_backend}. Usa auto, mlx o transformers."
            )

        mlx_path, hf_path = self._model_paths(model_name)

        if not mlx_path.exists() and not hf_path.exists():
            self._ensure_hf_model_downloaded(model_name=model_name, hf_path=hf_path)

        if preferred_backend in {"auto", "mlx"} and mlx_path.exists():
            self._load_mlx_model(model_name=model_name, model_path=mlx_path)
            return

        # If MLX is forced but unavailable, fallback to transformers when HF weights exist.
        if preferred_backend == "mlx" and hf_path.exists():
            self._load_transformers_model(model_name=model_name, model_path=hf_path)
            return

        if preferred_backend in {"auto", "transformers"} and hf_path.exists():
            self._load_transformers_model(model_name=model_name, model_path=hf_path)
            return

        raise RuntimeError(
            f"No se encontro un backend local utilizable para {model_name}. "
            f"MLX esperado en {mlx_path} o HF esperado en {hf_path}."
        )

    def _load_mlx_model(self, model_name: str, model_path: Path) -> None:
        if self.settings.model_backend == "transformers":
            return

        if not self._install_dep_if_allowed("mlx_vlm", "mlx-vlm"):
            raise RuntimeError(
                "mlx-vlm no esta instalado y no se pudo resolver automaticamente. "
                "Instala dependencias o usa MODEL_BACKEND=transformers."
            )

        try:
            from mlx_vlm import generate, load
        except ImportError as exc:
            raise RuntimeError(
                "mlx-vlm is not installed. Install requirements and make sure MLX is available."
            ) from exc

        if not model_path.exists():
            raise RuntimeError(
                f"Modelo MLX no encontrado en: {model_path}. "
                "Ejecuta primero: python scripts/prepare_models.py"
            )

        model, processor = load(str(model_path))
        self._loaded[model_name] = {
            "model": model,
            "processor": processor,
            "generate_fn": generate,
            "backend": "mlx",
            "kind": model_name,
        }

    def _load_transformers_model(self, model_name: str, model_path: Path) -> None:
        if not self._install_dep_if_allowed("transformers", "transformers"):
            raise RuntimeError(
                "transformers no esta instalado y no se pudo resolver automaticamente."
            )

        try:
            from transformers import (
                AutoModelForCausalLM,
                AutoProcessor,
                AutoTokenizer,
                CLIPImageProcessor,
                LlavaForConditionalGeneration,
                LlavaProcessor,
                Qwen2VLForConditionalGeneration,
                Qwen2_5_VLForConditionalGeneration,
            )
        except ImportError as exc:
            raise RuntimeError(
                "transformers no esta instalado. Instala dependencias antes de iniciar el proyecto."
            ) from exc

        if not model_path.exists():
            raise RuntimeError(
                f"Modelo HF no encontrado en: {model_path}. "
                "Ejecuta primero: python scripts/prepare_models.py --skip-convert"
            )

        if model_name == "moondream2":
            self._seed_transformers_module_cache(model_path)
        if model_name == "llava-1.5-7b":
            # float32 en CPU; float16 causaria "Invalid buffer size" si MPS intenta un alloc de ~13 GB
            torch_dtype = torch.float32
        elif model_name in {"qwen2-vl-2b", "qwen2.5-vl-3b"}:
            torch_dtype = torch.float16 if torch.backends.mps.is_available() else torch.float32
        else:
            torch_dtype = torch.float16 if torch.backends.mps.is_available() else torch.float32

        # Tanto LLaVA 7B (~13 GB) como Qwen2-VL se cargan primero en CPU con low_cpu_mem_usage.
        # accelerate con device_map="mps" intenta crear un buffer MPS contiguo del tamaño total
        # del modelo durante la carga, disparando "Invalid buffer size" en Apple Silicon.
        # Solución: cargar sin device_map, low_cpu_mem_usage=True, luego .to(device) manual.
        device_map: dict | None = None
        if model_name not in {"llava-1.5-7b", "qwen2-vl-2b", "qwen2.5-vl-3b"}:
            try:
                import accelerate  # noqa: F401
                device_map = {"": "mps"} if torch.backends.mps.is_available() else {"": "cpu"}
            except ImportError:
                device_map = None

        load_kwargs: dict[str, Any] = {
            "local_files_only": self.settings.local_files_only,
            "torch_dtype": torch_dtype,
            "device_map": device_map,
        }
        # LLaVA y Qwen2-VL: carga capa a capa en RAM sin intermediarios MPS.
        if model_name in {"llava-1.5-7b", "qwen2-vl-2b", "qwen2.5-vl-3b"}:
            load_kwargs["low_cpu_mem_usage"] = True

        if model_name == "moondream2":
            load_kwargs["trust_remote_code"] = True

        quantization = self.settings.llava_quantization.lower().strip()
        if model_name == "llava-1.5-7b":
            # bitsandbytes quantization is generally CUDA-oriented; avoid forcing it on MPS.
            if not torch.backends.mps.is_available():
                if quantization == "8bit":
                    load_kwargs["load_in_8bit"] = True
                elif quantization == "4bit":
                    load_kwargs["load_in_4bit"] = True

        try:
            if model_name == "llava-1.5-7b":
                model = LlavaForConditionalGeneration.from_pretrained(str(model_path), **load_kwargs)
            elif model_name == "qwen2-vl-2b":
                model = Qwen2VLForConditionalGeneration.from_pretrained(str(model_path), **load_kwargs)
            elif model_name == "qwen2.5-vl-3b":
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_path), **load_kwargs)
            else:
                model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
        except Exception as exc:
            # Common migration case: previous incompatible LLaVA checkpoint downloaded in local path.
            # Auto-refresh with the HF-compatible repo and retry once.
            if (
                model_name == "llava-1.5-7b"
                and "Unrecognized configuration class" in str(exc)
                and self.settings.auto_download_models
            ):
                self._refresh_hf_model_download(model_name=model_name, hf_path=model_path)
                model = LlavaForConditionalGeneration.from_pretrained(str(model_path), **load_kwargs)
            else:
                raise
        if device_map is None:
            if model_name == "llava-1.5-7b":
                # LLaVA permanece en CPU; nunca va a MPS.
                model = model.to("cpu")
            elif model_name in {"qwen2-vl-2b", "qwen2.5-vl-3b"} and torch.backends.mps.is_available():
                # Mover capa a capa a MPS para evitar la asignacion de un bloque contiguo de ~5 GB.
                # Si aun falla (MPS sin memoria suficiente), queda en CPU.
                try:
                    for submodule in model.children():
                        submodule.to("mps")
                    model = model.to("mps")
                except RuntimeError:
                    model = model.to("cpu")
            elif torch.backends.mps.is_available():
                model = model.to("mps")
        model.eval()

        processor = None
        if model_name in {"qwen2-vl-2b", "qwen2.5-vl-3b"}:
            try:
                # max_pixels limita la resolucion de entrada para evitar activaciones MPS > limite.
                # Los defaults de Qwen2-VL/Qwen2.5-VL pueden crear buffers de varios GB.
                # Con 512*28*28 ≈ 400k pixels cubre hasta ~840x480 sin saturar MPS.
                processor = AutoProcessor.from_pretrained(
                    str(model_path),
                    local_files_only=self.settings.local_files_only,
                    min_pixels=64 * 28 * 28,
                    max_pixels=512 * 28 * 28,
                )
            except Exception as exc:
                raise RuntimeError(
                    "No se pudo inicializar el processor de Qwen2-VL/Qwen2.5-VL en backend transformers. "
                    f"Error: {exc}"
                ) from exc

        if model_name == "llava-1.5-7b":
            processor_error: Exception | None = None
            try:
                processor = AutoProcessor.from_pretrained(
                    str(model_path),
                    local_files_only=self.settings.local_files_only,
                )
            except Exception as exc:
                processor_error = exc
                # Fallback for local snapshots that miss preprocessor_config.json.
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        str(model_path),
                        local_files_only=self.settings.local_files_only,
                    )
                    # Original LLaVA checkpoints don't register <image> as a special token,
                    # but LlavaForConditionalGeneration needs it at a fixed ID (32000).
                    # If the token maps to unk_token_id it was not registered; add it now.
                    if tokenizer.convert_tokens_to_ids("<image>") in (
                        tokenizer.unk_token_id,
                        0,
                    ):
                        tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})

                    image_size = 336
                    vision_cfg = getattr(getattr(model, "config", None), "vision_config", None)
                    if vision_cfg is not None:
                        image_size = int(getattr(vision_cfg, "image_size", image_size) or image_size)

                    # patch_size: CLIP ViT-L/14 uses 14 px patches → (336/14)^2 = 576 image tokens.
                    patch_size = 14
                    if vision_cfg is not None:
                        patch_size = int(getattr(vision_cfg, "patch_size", patch_size) or patch_size)

                    image_processor = CLIPImageProcessor(
                        size={"shortest_edge": image_size},
                        crop_size={"height": image_size, "width": image_size},
                        image_mean=[0.48145466, 0.4578275, 0.40821073],
                        image_std=[0.26862954, 0.26130258, 0.27577711],
                    )
                    processor = LlavaProcessor(image_processor=image_processor, tokenizer=tokenizer)
                    # Required by LlavaForConditionalGeneration to count image tokens correctly.
                    processor.patch_size = patch_size
                    processor.vision_feature_select_strategy = "default"
                except Exception as fallback_exc:
                    raise RuntimeError(
                        "No se pudo inicializar el processor de LLaVA. "
                        f"Error AutoProcessor: {processor_error}. "
                        f"Error fallback LlavaProcessor: {fallback_exc}."
                    ) from fallback_exc

        if model_name == "llava-1.5-7b":
            backend_name = "transformers-cpu"
        elif model_name in {"qwen2-vl-2b", "qwen2.5-vl-3b"} and torch.backends.mps.is_available():
            backend_name = "transformers-mps"
        else:
            backend_name = "transformers"

        self._loaded[model_name] = {
            "model": model,
            "processor": processor,
            "generate_fn": None,
            "backend": backend_name,
            "kind": model_name,
        }

    @staticmethod
    def _seed_transformers_module_cache(model_dir: Path) -> None:
        cache_dir = Path.home() / ".cache" / "huggingface" / "modules" / "transformers_modules" / model_dir.name
        cache_dir.mkdir(parents=True, exist_ok=True)

        for source_file in model_dir.glob("*.py"):
            shutil.copy2(source_file, cache_dir / source_file.name)

    def describe_image(
        self,
        image: Image.Image,
        temperature: float,
        max_tokens: int,
        prompt: str = "Describe this image in detail.",
        length: str = "normal",
        model_name: str = "moondream2",
    ) -> str:
        """Returns an English caption from selected vision model.

        Args:
            length: Caption length for the transformers backend — 'short', 'normal' or 'long'.
                    Passed to model.caption(). Ignored when using query-style prompts.
        """
        self._load_model(model_name)
        slot = self._loaded[model_name]
        model = slot["model"]
        processor = slot["processor"]
        generate_fn = slot["generate_fn"]
        backend = slot["backend"]
        kind = slot["kind"]
        image = image.convert("RGB")

        rendered_prompt = prompt
        if length == "short":
            rendered_prompt = f"{prompt} Keep the answer concise (max 1 sentence)."
        elif length == "long":
            rendered_prompt = f"{prompt} Provide a rich detailed answer with context."

        if backend == "transformers" and kind == "moondream2":
            caption_length = length if length in {"short", "normal", "long"} else "normal"
            output = model.caption(image, length=caption_length)
            if isinstance(output, dict) and "caption" in output:
                return str(output["caption"]).strip()
            return str(output).strip()

        if backend in {"transformers", "transformers-cpu", "transformers-mps"} and kind == "llava-1.5-7b":
            if processor is None:
                raise RuntimeError("No se pudo inicializar el processor de LLaVA en backend transformers.")

            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": rendered_prompt},
                        {"type": "image"},
                    ],
                }
            ]
            try:
                text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            except Exception:
                text_prompt = f"USER: <image>\n{rendered_prompt}\nASSISTANT:"

            inputs = processor(images=image, text=text_prompt, return_tensors="pt")
            model_device = next(model.parameters()).device
            inputs = {k: v.to(model_device) for k, v in inputs.items()}

            generated = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                **( {"temperature": temperature} if temperature > 0 else {} ),
            )

            input_len = inputs["input_ids"].shape[1] if "input_ids" in inputs else 0
            generated_only = generated[:, input_len:] if input_len > 0 else generated
            output_text = processor.batch_decode(generated_only, skip_special_tokens=True)[0]
            return output_text.strip()

        if backend in {"transformers", "transformers-cpu", "transformers-mps"} and kind in {"qwen2-vl-2b", "qwen2.5-vl-3b"}:
            if processor is None:
                raise RuntimeError("No se pudo inicializar el processor de Qwen2-VL/Qwen2.5-VL en backend transformers.")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": rendered_prompt},
                    ],
                }
            ]

            try:
                text_prompt = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                text_prompt = rendered_prompt

            inputs = processor(
                text=[text_prompt],
                images=[image],
                padding=True,
                return_tensors="pt",
            )
            model_device = next(model.parameters()).device
            inputs = {k: v.to(model_device) for k, v in inputs.items()}

            _sample = temperature > 0
            _gen_kwargs = {"max_new_tokens": max_tokens, "do_sample": _sample}
            if _sample:
                _gen_kwargs["temperature"] = temperature
            else:
                # Sobreescribir los defaults del generation_config para evitar warnings
                _gen_kwargs["temperature"] = None
                _gen_kwargs["top_p"] = None
                _gen_kwargs["top_k"] = None
            generated_ids = model.generate(**inputs, **_gen_kwargs)

            input_ids = inputs.get("input_ids")
            if input_ids is not None:
                trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(input_ids, generated_ids)
                ]
            else:
                trimmed = generated_ids

            output_text = processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            return output_text.strip()

        # mlx-vlm API can vary by version, so we support common signatures.
        try:
            output = generate_fn(
                model=model,
                processor=processor,
                image=image,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except TypeError:
            output = generate_fn(
                model,
                processor,
                image,
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        if isinstance(output, dict) and "text" in output:
            return str(output["text"]).strip()
        return str(output).strip()

    def backend_for_model(self, model_name: str) -> str:
        self._load_model(model_name)
        return str(self._loaded[model_name]["backend"])

    def detect_objects(self, image: Image.Image, object_name: str) -> int:
        """Return the count of detected instances of *object_name* in *image*.

        Uses moondream2's detect() API (transformers backend).  Returns 0 on any
        failure so the caller never has to handle exceptions.
        """
        return self.detect_objects_with_model(image=image, object_name=object_name, model_name="moondream2")

    def detect_objects_with_model(self, image: Image.Image, object_name: str, model_name: str) -> int:
        self._load_model(model_name)
        image = image.convert("RGB")
        slot = self._loaded[model_name]

        if slot["backend"] == "transformers" and slot["kind"] == "moondream2":
            try:
                result = slot["model"].detect(image, object_name)
                if isinstance(result, dict):
                    items = result.get("objects", result.get("detections", []))
                    return len(items)
                if isinstance(result, list):
                    return len(result)
            except Exception:
                pass

        try:
            answer = self.describe_image(
                image=image,
                temperature=0.0,
                max_tokens=32,
                prompt=f"How many {object_name}s are visible in this image? Reply with only a number.",
                length="short",
                model_name=model_name,
            )
            match = re.search(r"\d+", answer)
            if match:
                return int(match.group(0))
        except Exception:
            pass
        return 0
