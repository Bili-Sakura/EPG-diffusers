# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch

try:
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.schedulers.scheduling_utils import SchedulerMixin
    from diffusers.utils import BaseOutput
except Exception:  # pragma: no cover
    class BaseOutput(dict):
        def __post_init__(self):
            self.update(self.__dict__)

    class _Config(dict):
        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as error:
                raise AttributeError(key) from error

    class ConfigMixin:
        config_name = "scheduler_config.json"

    def register_to_config(init):
        def wrapper(self, *args, **kwargs):
            import inspect
            signature = inspect.signature(init)
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            self.config = _Config({key: value for key, value in bound.arguments.items() if key != "self"})
            init(self, *args, **kwargs)
        return wrapper

    class SchedulerMixin:
        def __init__(self, *args, **kwargs):
            pass


@dataclass
class EPGRepresentationKarrasSchedulerOutput(BaseOutput):
    prev_sample: torch.Tensor


def _append_dims(tensor: torch.Tensor, target_dims: int) -> torch.Tensor:
    dims_to_append = target_dims - tensor.ndim
    if dims_to_append < 0:
        raise ValueError(f"input has {tensor.ndim} dims but target_dims is {target_dims}")
    return tensor[(...,) + (None,) * dims_to_append]


def _x0_to_d(sample: torch.Tensor, sigma: torch.Tensor, denoised: torch.Tensor) -> torch.Tensor:
    return (sample - denoised) / _append_dims(sigma, sample.ndim)


class EPGRepresentationKarrasScheduler(SchedulerMixin, ConfigMixin):
    """
    Karras-style sigma scheduler used by EPG pixel-space diffusion and consistency models.
    """

    config_name = "scheduler_config.json"
    order = 2

    @register_to_config
    def __init__(
        self,
        sigma_data: float = 0.5,
        sigma_max: float = 80.0,
        sigma_min: float = 0.002,
        rho: float = 7.0,
        prediction_target: str = "x0",
        sampler: str = "heun",
    ):
        self.sigmas: Optional[torch.Tensor] = None
        self.timesteps: Optional[torch.Tensor] = None
        self._step_index: Optional[int] = None

    @property
    def init_noise_sigma(self) -> float:
        return self.config.sigma_max

    def set_timesteps(self, num_inference_steps: int, device: Union[str, torch.device] = None):
        ramp = torch.linspace(0, 1, num_inference_steps)
        min_inv_rho = self.config.sigma_min ** (1 / self.config.rho)
        max_inv_rho = self.config.sigma_max ** (1 / self.config.rho)
        sigmas = (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** self.config.rho
        sigmas = torch.cat([sigmas, torch.zeros(1)])
        self.sigmas = sigmas.to(device=device)
        self.timesteps = self.sigmas[:-1]
        self._step_index = None

    def scale_noise_for_initial_sample(self, sample: torch.Tensor) -> torch.Tensor:
        image_scale = sample.shape[-2] / 64.0
        return sample * (self.config.sigma_max * image_scale)

    def scale_sigmas(self, sigmas: torch.Tensor, image_size: int) -> torch.Tensor:
        return sigmas * (image_size / 64.0)

    def sigma_to_model_timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        return 1000.0 * 0.25 * torch.log(sigma + 1e-44)

    def model_timestep_to_sigma(self, timestep: torch.Tensor) -> torch.Tensor:
        return torch.exp(timestep / 250.0) - 1e-44

    def get_boundary_scalings(self, sigma: torch.Tensor, image_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sigma_min = self.config.sigma_min * (image_size / 64.0)
        c_skip = self.config.sigma_data**2 / ((sigma - sigma_min) ** 2 + self.config.sigma_data**2)
        c_out = (sigma - sigma_min) * self.config.sigma_data / (sigma**2 + self.config.sigma_data**2) ** 0.5
        c_in = 1.0 / (sigma**2 + self.config.sigma_data**2) ** 0.5
        return c_skip, c_out, c_in

    def scale_model_input(self, sample: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        _, _, c_in = self.get_boundary_scalings(sigma, sample.shape[-2])
        return _append_dims(c_in, sample.ndim) * sample

    def combine_denoised(self, sample: torch.Tensor, model_output: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        c_skip, c_out, _ = self.get_boundary_scalings(sigma, sample.shape[-2])
        if self.config.prediction_target == "edm":
            c_skip = _append_dims(c_skip, sample.ndim)
            c_out = _append_dims(c_out, sample.ndim)
            return c_skip * sample + c_out * model_output
        return model_output

    def step(
        self,
        model_output: torch.Tensor,
        sigma: torch.Tensor,
        sample: torch.Tensor,
        sigma_next: Optional[torch.Tensor] = None,
        second_model_output: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
    ) -> Union[EPGRepresentationKarrasSchedulerOutput, Tuple[torch.Tensor]]:
        del generator
        if sigma_next is None:
            raise ValueError("sigma_next is required for EPGRepresentationKarrasScheduler.step")
        denoised = self.combine_denoised(sample, model_output, sigma).clamp(-1, 1)
        to_d = _x0_to_d
        if self.config.sampler == "heun":
            prev_sample = self._heun_step(sample, sigma, sigma_next, denoised, to_d, second_model_output)
        elif self.config.sampler == "euler":
            prev_sample = self._euler_step(sample, sigma, sigma_next, denoised, to_d)
        elif self.config.sampler == "onestep":
            prev_sample = denoised
        else:
            raise ValueError(f"Unsupported sampler: {self.config.sampler}")
        if not return_dict:
            return (prev_sample,)
        return EPGRepresentationKarrasSchedulerOutput(prev_sample=prev_sample)

    def _euler_step(self, sample, sigma, sigma_next, denoised, to_d):
        derivative = to_d(sample, sigma, denoised)
        return sample + derivative * (sigma_next - sigma)

    def _heun_step(self, sample, sigma, sigma_next, denoised, to_d, second_model_output):
        derivative = to_d(sample, sigma, denoised)
        dt = sigma_next - sigma
        if float(sigma_next.item() if torch.is_tensor(sigma_next) else sigma_next) == 0.0:
            return sample + derivative * dt
        if second_model_output is None:
            raise ValueError("Heun sampling requires `second_model_output` from a second denoiser evaluation.")
        sample_2 = sample + derivative * dt
        denoised_2 = self.combine_denoised(sample_2, second_model_output, sigma_next).clamp(-1, 1)
        derivative_2 = to_d(sample_2, sigma_next, denoised_2)
        return sample + (derivative + derivative_2) * 0.5 * dt
