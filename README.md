# EPG Diffusers

[![arXiv](https://img.shields.io/badge/ArXiv%20Paper-2510.12586-b31b1b.svg)](https://arxiv.org/pdf/2510.12586) [![project page](https://img.shields.io/badge/Project%20Page-EPG-blue.svg)](https://amap-ml.github.io/EPG/)

Diffusers-style integration of **EPG** (End-to-End Pixel-Space Generative Modeling via Self-Supervised Pre-Training). The legacy standalone training, preprocessing, and `rcm/` codepaths have been removed so the tree mirrors the package layout used by [NiT-diffusers](https://github.com/Bili-Sakura/NiT-diffusers.git) and can be upstreamed into [huggingface/diffusers](https://github.com/huggingface/diffusers).

<img src="figures/main_figure2.png" width=85% alt="EPG results">

## Package layout

- `src/diffusers/models/transformers/transformer_epg.py` — `EPGTransformer2DModel`
- `src/diffusers/schedulers/scheduling_representation_karras.py` — `EPGRepresentationKarrasScheduler`
- `src/diffusers/pipelines/epg/pipeline_epg.py` — `EPGPipeline`
- `scripts/convert_epg_to_diffusers.py` — convert `nnet_ema.pth` checkpoints
- `scripts/sample_epg.py` — sample from a converted pipeline

See [README_DIFFUSERS.md](README_DIFFUSERS.md) for conversion and sampling details.

## Install

```bash
pip install -e ".[dev]"
```

Optional faster attention:

```bash
pip install -e ".[xformers]"
```

## Convert a checkpoint

```bash
python scripts/convert_epg_to_diffusers.py \
  --checkpoint /path/to/nnet_ema.pth \
  --output epg-xl-diffusers \
  --model-size epg-xl \
  --prediction-target x0 \
  --sampler heun \
  --check-load
```

Model presets: `epg-xl`, `epg-xxl`, `epg-g`, `epg-l-256`, `epg-l-512`.

## Sample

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

## Checkpoints

Pre-trained and fine-tuned weights are published on [Hugging Face](https://huggingface.co/jiachenlei/EPG). After download, point `--checkpoint` at `nnet_ema.pth`.

| Model | Task | FID | Hub |
| -- | -- | -- | -- |
| EPG-XL/16 | DM on IN-256 | 2.04 | [EPG-XL16-imagenet256](https://huggingface.co/jiachenlei/EPG/tree/main/EPG-XL16-imagenet256) |
| EPG-XXL/16 | DM on IN-256 | 1.87 | [EPG-XXL16-imagenet256](https://huggingface.co/jiachenlei/EPG/tree/main/EPG-XXL16-imagenet256) |
| EPG-G/16 | DM on IN-256 | 1.58 | [EPG-G16-imagenet256](https://huggingface.co/jiachenlei/EPG/tree/main/EPG-G16-imagenet256) |
| EPG-L/32 | DM on IN-512 | 2.35 | [EPG-L32-imagenet512](https://huggingface.co/jiachenlei/EPG/tree/main/EPG-L32-imagenet512) |

## Tests

```bash
pytest tests/
```

## Citation

```bibtex
@article{lei2025advancing,
  title={There is No VAE: End-to-End Pixel Space Generative Modeling via Self-supervised Pre-training},
  author={Lei, Jiachen and Liu, Keli and Berner, Julius and Yu, Haiming and Zheng, Hongkai and Wu, Jiahong and Chu, Xiangxiang},
  journal={arXiv preprint arXiv:2510.12586},
  year={2025}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
