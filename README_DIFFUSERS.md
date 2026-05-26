EPG Diffusers integration
=========================

This repository mirrors the structure expected for upstream Diffusers integration.
The core implementation lives under `src/diffusers`:

- `models/transformers/transformer_epg.py` provides `EPGTransformer2DModel`
  as a `ModelMixin`/`ConfigMixin` pixel-space U-ViT transformer.
- `schedulers/scheduling_representation_karras.py` provides
  `EPGRepresentationKarrasScheduler` with Karras sigmas and Heun/Euler samplers.
- `pipelines/epg/pipeline_epg.py` provides `EPGPipeline` for class-conditional
  pixel-space image generation with interval classifier-free guidance.
- `scripts/convert_epg_to_diffusers.py` converts original EPG checkpoints
  (`nnet_ema.pth`) into a Diffusers pipeline directory.
- `scripts/sample_epg.py` samples from a converted pipeline.

Convert a checkpoint
--------------------

```bash
python scripts/convert_epg_to_diffusers.py \
  --checkpoint /path/to/nnet_ema.pth \
  --output epg-xl-diffusers \
  --model-size epg-xl \
  --prediction-target x0 \
  --sampler heun \
  --check-load
```

The output directory contains:

```text
model_index.json
scheduler/scheduler_config.json
transformer/config.json
transformer/diffusion_pytorch_model.safetensors
```

Sample from a converted checkpoint
----------------------------------

```bash
python scripts/sample_epg.py \
  --model epg-xl-diffusers \
  --class-label 207 \
  --height 256 \
  --width 256 \
  --num-inference-steps 32 \
  --guidance-scale 2.5 \
  --guidance-low 0.19 \
  --guidance-high 1.61
```

For direct upstreaming to `huggingface/diffusers`, copy the files under
`src/diffusers` into the corresponding Diffusers package locations and add the
classes to Diffusers' lazy import tables.
