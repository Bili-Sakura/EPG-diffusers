# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import reduce
from operator import mul
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.models.modeling_utils import ModelMixin
    from diffusers.utils import BaseOutput
except Exception:  # pragma: no cover - allows testing this subtree outside diffusers.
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
        config_name = "config.json"

    class ModelMixin(nn.Module):
        pass

    def register_to_config(init):
        def wrapper(self, *args, **kwargs):
            import inspect

            signature = inspect.signature(init)
            bound = signature.bind(self, *args, **kwargs)
            bound.apply_defaults()
            self.config = _Config({key: value for key, value in bound.arguments.items() if key != "self"})
            init(self, *args, **kwargs)

        return wrapper


try:
    import einops
except ImportError as error:  # pragma: no cover
    raise ImportError("Install einops to use EPGTransformer2DModel.") from error

try:
    import xformers.ops as xops

    _ATTENTION_MODE = "xformers"
except Exception:
    xops = None
    _ATTENTION_MODE = "math"


@dataclass
class EPGTransformer2DModelOutput(BaseOutput):
    sample: torch.FloatTensor


def _to_2tuple(value):
    if isinstance(value, tuple):
        return value
    return (value, value)


def _trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    with torch.no_grad():
        nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class EPGLayerNorm(nn.LayerNorm):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states.float()).type(hidden_states.dtype)


class EPGAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_drop_rate = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = hidden_states.shape
        qkv = self.qkv(hidden_states)
        if _ATTENTION_MODE == "xformers" and xops is not None:
            qkv = einops.rearrange(qkv, "B L (K H D) -> K B L H D", K=3, H=self.num_heads)
            query, key, value = qkv[0], qkv[1], qkv[2]
            hidden_states = xops.memory_efficient_attention(query, key, value, p=self.attn_drop_rate)
            hidden_states = einops.rearrange(hidden_states, "B L H D -> B L (H D)", H=self.num_heads)
        else:
            qkv = einops.rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
            query, key, value = qkv[0], qkv[1], qkv[2]
            attention = (query @ key.transpose(-2, -1)) * self.scale
            attention = attention.softmax(dim=-1)
            attention = self.attn_drop(attention)
            hidden_states = (attention @ value).transpose(1, 2).reshape(batch_size, seq_len, channels)
        hidden_states = self.proj(hidden_states)
        return self.proj_drop(hidden_states)


class EPGMlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: Optional[int] = None, out_features: Optional[int] = None, drop: float = 0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.drop(hidden_states)
        hidden_states = self.fc2(hidden_states)
        return self.drop(hidden_states)


class EPGBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer=EPGLayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = EPGAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = EPGMlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


def _modulate(hidden_states: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return hidden_states * (1 + scale) + shift


class EPGDecoderBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        encoder_dim: int,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        skip_post_norm: bool = True,
        norm_layer=EPGLayerNorm,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = EPGAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=proj_drop
        )
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.skip_linear = nn.Linear(encoder_dim + dim, dim)
        self.skip_norm = nn.LayerNorm(dim) if skip_post_norm else nn.Identity()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(encoder_dim, 6 * dim, bias=True))
        self.mlp = EPGMlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, hidden_states: torch.Tensor, conditioning: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        if skip is not None:
            hidden_states = self.skip_linear(torch.cat([hidden_states, skip], dim=2))
            hidden_states = self.skip_norm(hidden_states)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(conditioning).chunk(6, dim=2)
        hidden_states = hidden_states + gate_msa * self.attn(_modulate(self.norm1(hidden_states), shift_msa, scale_msa))
        hidden_states = hidden_states + gate_mlp * self.mlp(_modulate(self.norm2(hidden_states), shift_mlp, scale_mlp))
        return hidden_states


class EPGPatchEmbed(nn.Module):
    def __init__(self, image_size: int, patch_size: int, in_channels: int, embed_dim: int):
        super().__init__()
        image_size = _to_2tuple(image_size)
        patch_size = _to_2tuple(patch_size)
        self.patch_size = patch_size
        self.grid_size = (image_size[0] // patch_size[0], image_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.proj(hidden_states)
        return hidden_states.flatten(2).transpose(1, 2)


class EPGTransformer2DModel(ModelMixin, ConfigMixin):
    r"""
    Pixel-space EPG diffusion transformer (U-ViT style encoder-decoder).

    This class mirrors the original `EPGViT` architecture so converted checkpoints keep
    identical parameter names.
    """

    config_name = "config.json"

    @register_to_config
    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: Optional[float] = None,
        tokens: int = 1,
        decoder_depth: int = 12,
        decoder_embed_dim: int = 1584,
        decoder_num_heads: int = 22,
        num_classes: int = 1000,
        skip_post_norm: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__()
        norm_layer = EPGLayerNorm
        self.in_chans = in_channels
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.patch_embed = EPGPatchEmbed(image_size, patch_size, in_channels, embed_dim)
        self.num_patches = (image_size // patch_size) ** 2
        self.extras = 1 + tokens
        self.tokens = tokens
        self.cls_token = nn.Parameter(torch.zeros(1, tokens, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.extras + self.num_patches, embed_dim))
        self.time_embed = nn.Identity()
        self.blocks = nn.ModuleList(
            [
                EPGBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    norm_layer=norm_layer,
                    drop=drop,
                    attn_drop=attn_drop,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self.decoder_blocks = nn.ModuleList(
            [
                EPGDecoderBlock(
                    dim=decoder_embed_dim,
                    encoder_dim=embed_dim,
                    num_heads=decoder_num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    norm_layer=norm_layer,
                    skip_post_norm=skip_post_norm,
                    proj_drop=drop,
                    attn_drop=attn_drop,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.encoder_to_decoder = nn.Linear(embed_dim, decoder_embed_dim) if decoder_embed_dim != embed_dim else None
        self.out_norm = nn.LayerNorm(decoder_embed_dim)
        self.out = nn.Linear(decoder_embed_dim, (patch_size**2) * in_channels)
        self.class_embed = nn.Embedding(num_classes + 1, embed_dim)
        self._init_weights()

    def _init_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        nn.init.normal_(self.cls_token, std=1e-6)
        _trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        for block in self.decoder_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.normal_(self.class_embed.weight, std=0.02)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and "qkv" in name:
                val = math.sqrt(6.0 / float(module.weight.shape[0] // 3 + module.weight.shape[1]))
                nn.init.uniform_(module.weight, -val, val)
            elif isinstance(module, EPGLayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
        val = math.sqrt(6.0 / float(3 * reduce(mul, self.patch_embed.patch_size, 1) + self.embed_dim))
        nn.init.uniform_(self.patch_embed.proj.weight, -val, val)
        nn.init.zeros_(self.patch_embed.proj.bias)

    def unpatchify(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_patch = int(math.sqrt(self.num_patches))
        return einops.rearrange(
            hidden_states,
            "b (m n) (p1 p2 c) -> b c (m p1) (n p2)",
            m=num_patch,
            n=num_patch,
            p1=self.patch_size,
            p2=self.patch_size,
            c=self.in_chans,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: Union[torch.Tensor, float, int],
        class_labels: Optional[torch.LongTensor] = None,
        return_dict: bool = True,
    ) -> Union[EPGTransformer2DModelOutput, torch.Tensor]:
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=hidden_states.device, dtype=hidden_states.dtype)
        timestep = timestep.to(device=hidden_states.device, dtype=hidden_states.dtype).flatten()
        if timestep.shape[0] == 1:
            timestep = timestep.expand(hidden_states.shape[0])

        hidden_states = self.patch_embed(hidden_states)
        batch_size = hidden_states.shape[0]
        time_token = self.time_embed(timestep_embedding(timestep, self.embed_dim)).unsqueeze(1)
        hidden_states = torch.cat((time_token, hidden_states), dim=1)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        if class_labels is None:
            raise ValueError("class_labels are required for EPGTransformer2DModel.")
        class_labels = class_labels.to(hidden_states.device, dtype=torch.long).reshape(-1)
        class_token = self.class_embed(class_labels).unsqueeze(1)
        cond = cls_tokens + class_token
        hidden_states = torch.cat((cond, hidden_states), dim=1)
        hidden_states = hidden_states + self.pos_embed

        skip = []
        for block in self.blocks:
            hidden_states = block(hidden_states)
            skip.append(hidden_states)
        hidden_states = self.norm(hidden_states)
        if self.encoder_to_decoder is not None:
            hidden_states = self.encoder_to_decoder(hidden_states)
        time_token = time_token + class_token
        for block in self.decoder_blocks:
            hidden_states = block(hidden_states, time_token, skip.pop() if skip else None)
        hidden_states = self.out_norm(hidden_states[:, self.extras :])
        hidden_states = self.out(hidden_states)
        sample = self.unpatchify(hidden_states)
        if not return_dict:
            return sample
        return EPGTransformer2DModelOutput(sample=sample)
