# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from PIL import Image

try:
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline
    from diffusers.utils import BaseOutput
    from diffusers.utils.torch_utils import randn_tensor
except Exception:  # pragma: no cover
    class BaseOutput(dict):
        def __post_init__(self):
            self.update(self.__dict__)

    class DiffusionPipeline(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.register_modules = lambda **kwargs: None
            self._execution_device = "cpu"

    class VaeImageProcessor:
        def postprocess(self, image, output_type="pil"):
            if output_type == "pil":
                image = ((image + 1) * 127.5).clamp(0, 255).to(torch.uint8)
                return [Image.fromarray(sample.permute(1, 2, 0).cpu().numpy()) for sample in image]
            return image

    def randn_tensor(shape, generator=None, device=None, dtype=None):
        return torch.randn(shape, generator=generator, device=device, dtype=dtype)


from ...models.transformers.transformer_epg import EPGTransformer2DModel
from ...schedulers.scheduling_representation_karras import EPGRepresentationKarrasScheduler, _x0_to_d


class EPGPipelineOutput(BaseOutput):
    images: List[Image.Image]


class EPGPipeline(DiffusionPipeline):
    r"""
    Pipeline for class-conditional pixel-space image generation with EPG.
    """

    model_cpu_offload_seq = "transformer"

    def __init__(
        self,
        transformer: EPGTransformer2DModel,
        scheduler: EPGRepresentationKarrasScheduler,
        id2label: Optional[Dict[Union[int, str], str]] = None,
    ):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler)
        self.image_processor = VaeImageProcessor(do_normalize=False, do_binarize=False, do_convert_rgb=True)
        self._id2label = self._normalize_id2label(id2label)
        self.labels = self._build_label2id(self._id2label)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        try:
            return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        except Exception:
            base_path = Path(pretrained_model_name_or_path)
            transformer = EPGTransformer2DModel.from_pretrained(str(base_path / "transformer"), **kwargs)
            scheduler = EPGRepresentationKarrasScheduler.from_pretrained(str(base_path / "scheduler"))
            id2label = cls._read_id2label_from_model_index(str(base_path))
            return cls(transformer=transformer, scheduler=scheduler, id2label=id2label)

    @staticmethod
    def _normalize_id2label(id2label: Optional[Dict[Union[int, str], str]]) -> Dict[int, str]:
        if not id2label:
            return {}
        return {int(key): value for key, value in id2label.items()}

    @staticmethod
    def _read_id2label_from_model_index(variant_path: Optional[str]) -> Dict[int, str]:
        if not variant_path:
            return {}
        model_index_path = Path(variant_path).resolve() / "model_index.json"
        if not model_index_path.exists():
            return {}
        raw = json.loads(model_index_path.read_text(encoding="utf-8"))
        id2label = raw.get("id2label")
        if not isinstance(id2label, dict):
            return {}
        return {int(key): value for key, value in id2label.items()}

    @staticmethod
    def _build_label2id(id2label: Dict[int, str]) -> Dict[str, int]:
        label2id: Dict[str, int] = {}
        for class_id, value in id2label.items():
            for synonym in value.split(","):
                synonym = synonym.strip()
                if synonym:
                    label2id[synonym] = int(class_id)
        return dict(sorted(label2id.items()))

    @property
    def id2label(self) -> Dict[int, str]:
        return self._id2label

    def get_label_ids(self, label: Union[str, List[str]]) -> List[int]:
        if isinstance(label, str):
            label = [label]
        missing = [item for item in label if item not in self.labels]
        if missing:
            raise ValueError(f"Unknown label(s): {missing}")
        return [self.labels[item] for item in label]

    def _normalize_class_labels(self, class_labels: Union[int, str, List[Union[int, str]], torch.LongTensor]) -> torch.LongTensor:
        if torch.is_tensor(class_labels):
            return class_labels.to(device=self._execution_device, dtype=torch.long).reshape(-1)
        if isinstance(class_labels, int):
            class_label_ids = [class_labels]
        elif isinstance(class_labels, str):
            class_label_ids = self.get_label_ids(class_labels)
        elif class_labels and isinstance(class_labels[0], str):
            class_label_ids = self.get_label_ids(class_labels)
        else:
            class_label_ids = list(class_labels)
        return torch.tensor(class_label_ids, device=self._execution_device, dtype=torch.long).reshape(-1)

    def prepare_latents(
        self,
        batch_size: int,
        height: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]],
    ) -> torch.Tensor:
        latents = randn_tensor((batch_size, 3, height, width), generator=generator, device=device, dtype=dtype)
        return self.scheduler.scale_noise_for_initial_sample(latents)

    def _apply_interval_cfg(
        self,
        cond_output: torch.Tensor,
        uncond_output: torch.Tensor,
        sigma: torch.Tensor,
        guidance_scale: float,
        guidance_interval: Tuple[float, float],
        image_size: int,
    ) -> torch.Tensor:
        guidance_low, guidance_high = guidance_interval
        sigma_low = guidance_low * (image_size / 64.0)
        sigma_high = guidance_high * (image_size / 64.0)
        unscaled_sigma = self.scheduler.model_timestep_to_sigma(self.scheduler.sigma_to_model_timestep(sigma))
        if float(unscaled_sigma.item()) > sigma_low and float(unscaled_sigma.item()) <= sigma_high:
            return uncond_output + guidance_scale * (cond_output - uncond_output)
        return cond_output

    @torch.inference_mode()
    def __call__(
        self,
        class_labels: Union[int, str, List[Union[int, str]], torch.LongTensor],
        height: int = 256,
        width: int = 256,
        num_inference_steps: int = 32,
        guidance_scale: float = 1.0,
        guidance_interval: Tuple[float, float] = (0.19, 1.61),
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        output_type: str = "pil",
        return_dict: bool = True,
    ) -> Union[EPGPipelineOutput, Tuple]:
        self.scheduler.set_timesteps(num_inference_steps, device=self._execution_device)
        class_labels_tensor = self._normalize_class_labels(class_labels)
        batch_size = class_labels_tensor.shape[0]
        model_dtype = next(self.transformer.parameters()).dtype
        latents = self.prepare_latents(batch_size, height, width, model_dtype, self._execution_device, generator)
        null_labels = torch.full_like(class_labels_tensor, self.transformer.config.num_classes)

        sigmas = self.scheduler.scale_sigmas(self.scheduler.sigmas, height)

        def predict_denoised(scaled_input: torch.Tensor, sigma_value: torch.Tensor, labels: torch.LongTensor) -> torch.Tensor:
            model_timestep = self.scheduler.sigma_to_model_timestep(sigma_value.expand(batch_size))
            cond_output = self.transformer(scaled_input, model_timestep, labels, return_dict=True).sample
            if guidance_scale <= 1.0:
                return cond_output
            uncond_output = self.transformer(scaled_input, model_timestep, null_labels, return_dict=True).sample
            return self._apply_interval_cfg(
                cond_output, uncond_output, sigma_value, guidance_scale, guidance_interval, height
            )

        for step_index in range(len(sigmas) - 1):
            sigma = sigmas[step_index]
            sigma_next = sigmas[step_index + 1]
            sigma_batch = sigma.expand(batch_size)
            scaled_input = self.scheduler.scale_model_input(latents, sigma_batch)
            model_output = predict_denoised(scaled_input, sigma, class_labels_tensor)
            second_model_output = None
            if self.scheduler.config.sampler == "heun" and float(sigma_next.item()) != 0.0:
                denoised = self.scheduler.combine_denoised(latents, model_output, sigma_batch).clamp(-1, 1)
                sample_2 = latents + _x0_to_d(latents, sigma_batch, denoised) * (sigma_next - sigma_batch)
                scaled_input_2 = self.scheduler.scale_model_input(sample_2, sigma_next.expand(batch_size))
                second_model_output = predict_denoised(scaled_input_2, sigma_next, class_labels_tensor)
            latents = self.scheduler.step(
                model_output,
                sigma_batch,
                latents,
                sigma_next=sigma_next,
                second_model_output=second_model_output,
                return_dict=False,
            )[0]

        images = self.image_processor.postprocess(latents.clamp(-1, 1), output_type=output_type)
        if not return_dict:
            return (images,)
        return EPGPipelineOutput(images=images)
