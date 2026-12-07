# TGSR: Text-Grounded Diffusion for Faithful Image Super-Resolution

[![arXiv](https://img.shields.io/badge/arXiv-2610.14281-b31b1b.svg)](https://arxiv.org/abs/2610.14281)

## 📰 News
- 📄 Paper released on [arXiv](https://arxiv.org/abs/2610.14281).
- 💻 Code released.

> **TGSR** (Text-Grounded Super-Resolution) is a test-time framework that progressively identifies and suppresses likely hallucinated text regions during generation, without retraining the underlying SR backbone. It consists of two parts: (i) a **hallucinated-text detector**, a lightweight detection head on the frozen backbone's diffusion features that flags each restored text instance as readable or hallucinated, trained on a large-scale dataset curated from diverse diffusion-based SR outputs; and (ii) **readability-weighted guidance**, which steers hallucinated regions toward a non-diffusion upsampled LR image (SwinIR), while MUSIQ and CLIP-IQA terms keep perceptual quality.

<p align="center"><img src="assets/pipeline.png" width="100%"></p>

This repository provides TGSR on the [TeReDiff](https://github.com/cvlab-kaist/TAIR) backbone. TGSR improves the OCR-F1 of TeReDiff by 5.66 points on Real-Text and by 2.32 points on SA-Text-Test (degradation level 2).

| Method | Real-Text OCR-P / R / F1 ↑ | SA-Text-Test OCR-P / R / F1 ↑ |
|---|---|---|
| TeReDiff | 53.24 / **42.43** / 47.23 | 35.15 / **20.76** / 26.10 |
| + TGSR (ours) | **70.92** / 42.16 / **52.89** | **53.10** / 19.40 / **28.42** |

## Installation

```bash
conda create -n tgsr python=3.10 -y && conda activate tgsr
pip install "setuptools<81" wheel
pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e detectron2 --no-build-isolation
pip install -e testr --no-build-isolation --config-settings editable_mode=compat
```

Check the build:

```bash
python -c "import torch, detectron2, adet; from adet import _C; print(torch.__version__, torch.cuda.is_available())"
```

## Weights

```bash
# Download SD 2.1, SwinIR and the DiffBIR ControlNet into weights/
bash download_weights.sh
```

Also place the TeReDiff checkpoint from the [TAIR release](https://drive.google.com/drive/folders/1Xn0DaL-3ViXpl1pWHPvcmSejTDoIjAQn?usp=drive_link) at `weights/terediff.pt`. The detector is trained with `train_detector.py` (see below).

## Data

| dataset | use | source |
|---|---|---|
| Real-Text | evaluation | [TAIR release](https://huggingface.co/datasets/Min-Jaewon/Real-Text) |
| SA-Text-Test | evaluation | [TAIR release](https://huggingface.co/datasets/Min-Jaewon/SA-Text-test) |
| SA-Text | detector training | [TAIR release](https://huggingface.co/datasets/Min-Jaewon/SA-Text) |
| SA-Text-HTD | detector training | **TBD** |

## Inference

```bash
python val.py --config configs/val/tgsr_realtext.yaml              # one GPU
bash scripts/run_val.sh configs/val/tgsr_realtext.yaml 0,1,2,3     # 4 GPUs, then aggregation
```

Set `dataset.gt_img_path`, `dataset.lq_img_path` and (for TGSR / TGSR-lite) `exp_args.detector_ckpt_dir` in the config first. Results are saved to `exp_args.save_val_img_dir`. `--limit N` processes N images per shard; `--skip-existing` scores already restored images instead of regenerating them.

| config | paper |
|---|---|
| `terediff_realtext.yaml` | TeReDiff baseline |
| `tgsr_lite_realtext.yaml` | TGSR-lite (latent MSE only) |
| `tgsr_realtext.yaml` | TGSR (latent MSE + MUSIQ + CLIP-IQA) |

Settings in `exp_args` (paper symbol in parentheses):

| key | meaning |
|---|---|
| `dist_metric_weight` | loss weights; `musiq` and `clipiqa` are lambda_m and lambda_c |
| `grad_scale` (s) | guidance step length |
| `empty_mask_grad_scale` (rho) | step length when no region is flagged |
| `testr_non_readable_thr` (tau) | guide a region if p(non-readable) >= tau |
| `guidance_t_start`, `guidance_t_stop` | timestep range where guidance is active |
| `iqa_every_k` | apply the IQA terms every k steps |

## Training the detector

```bash
bash scripts/run_train_detector.sh configs/train/detector_htd.yaml 0,1,2,3
```

Expected data layout:

```
SA-Text-HTD/
├── sr/<degradation>/<sr_model>/<image>
├── lr/<degradation>/<image>
└── labels/<degradation>/<sr_model>.json     {img_id: {"x1_y1_x2_y2": text or "N/A"}}
sa_text/restoration_dataset.json
```

Checkpoints are saved to `outputs/detector_htd/<exp_name>/<step>.pt` and can be passed directly as `detector_ckpt_dir`.

## Acknowledgements

This code builds on [TAIR / TeReDiff](https://github.com/cvlab-kaist/TAIR), [DiffBIR](https://github.com/XPixelGroup/DiffBIR), [TESTR](https://github.com/mlpc-ucsd/TESTR), [AdelaiDet](https://github.com/aim-uofa/AdelaiDet), [detectron2](https://github.com/facebookresearch/detectron2) and [pyiqa](https://github.com/chaofengc/IQA-PyTorch).

## Citation

If you find TGSR useful in your research, please cite our paper:

```bibtex
@misc{hu2026tgsr,
  title={TGSR: Text-Grounded Diffusion for Faithful Image Super-Resolution},
  author={Hu, Zhiming and Zhang, Ran and Ye, Angela and Goyal, Raghav and Ali, Faraz and Aumentado-Armstrong, Tristan Ty and Rangrej, Samrudhdhi B. and Derpanis, Konstantinos G. and Mohomed, Iqbal and Levinshtein, Alex},
  year={2026},
  eprint={2610.14281},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2610.14281}
}
```
