import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diffusers.models.transformers.transformer_epg import EPGTransformer2DModel
from diffusers.schedulers.scheduling_representation_karras import EPGRepresentationKarrasScheduler


def test_epg_transformer_forward():
    model = EPGTransformer2DModel(
        image_size=64,
        patch_size=16,
        in_channels=3,
        embed_dim=32,
        depth=2,
        num_heads=4,
        decoder_depth=2,
        decoder_embed_dim=48,
        decoder_num_heads=4,
        num_classes=10,
    )
    sample = torch.randn(2, 3, 64, 64)
    timesteps = torch.tensor([100.0, 50.0])
    class_labels = torch.tensor([1, 2])
    output = model(sample, timesteps, class_labels)
    assert output.sample.shape == (2, 3, 64, 64)


def test_scheduler_euler_step():
    scheduler = EPGRepresentationKarrasScheduler(sampler="euler")
    sample = torch.ones(1, 3, 8, 8)
    model_output = torch.zeros_like(sample)
    sigma = torch.tensor([1.0])
    sigma_next = torch.tensor([0.5])
    output = scheduler.step(model_output, sigma, sample, sigma_next=sigma_next)
    assert output.prev_sample.shape == sample.shape
