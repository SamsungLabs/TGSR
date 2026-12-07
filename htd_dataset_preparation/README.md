# SA-Text-HTD label preparation

SA-Text-HTD labels say, for every GT text region of a restored image, whether the text is readable (the recognized string) or hallucinated (`N/A`). They are produced in four steps:

1. Degrade the GT images into LR images with several Real-ESRGAN-style degradations.
2. Super-resolve the LR images with several diffusion-based SR models.
3. `crop_text_regions.py` crops every GT text region out of the restored images.
4. `query_llm_text_recognition.py` sends each crop to a multimodal LLM (we use Qwen2.5-VL-72B) that either transcribes the text or answers `N/A` if it is not recognizable.

Steps 3 and 4 are run once per restored-image folder (one SR model on one degradation). Step 4 needs the `openai` package, which is in `requirements.txt`.

## 1. Degrade the GT images

`degrade_gt_images.py` degrades the SA-Text GT images (the `images/` folder of the SA-Text release, 119,495 512x512 JPEGs) 4x into 128x128 LR images with the Real-ESRGAN pipeline. It is adapted from SeeSR's `utils_data/make_paired_data.py`. Run it once per degradation setting (about 40 minutes per setting on one GPU):

```bash
python htd_dataset_preparation/degrade_gt_images.py \
    --gt_path <SA-Text>/images \
    --output_folder SA-Text-HTD/lr/tair_degradation \
    --preset tair
```

| argument | meaning |
|---|---|
| `--gt_path` | folder with the SA-Text GT images (`.jpg` or `.png`) |
| `--output_folder` | the LR images are saved here as `<img_id>.png`; this is `lr/<degradation>/` in the SA-Text-HTD layout of the main README |
| `--preset` | degradation setting, `tair`, `pasd` or `stablesr` (parameters below); the folder name in the layout is `<preset>_degradation` |
| `--batch_size` | default 32. The random choices of the degradation (resize direction and mode, Gaussian or Poisson noise, order of the last steps) are drawn once per batch, so this changes how diverse the degradations are |
| `--num_workers`, `--seed` | data loading workers (default 8) and random seed (default 1024) |
| `--limit` | only process the first N images, for a quick check |

The presets differ only in the parameters below. Everything else is shared: `resize_prob` `[0.2, 0.7, 0.1]` and `resize_prob2` `[0.3, 0.4, 0.3]` (up, down, keep), `gaussian_noise_prob` `0.5` and `gray_noise_prob` `0.4` in both stages, the blur kernel types and their probabilities, and USM sharpening of the GT before degrading.

| parameter | `tair` | `pasd` | `stablesr` |
|---|---|---|---|
| `resize_range` | [0.15, 1.5] | [0.3, 1.5] | [0.3, 1.5] |
| `noise_range` | [1, 30] | [1, 15] | [1, 15] |
| `poisson_scale_range` | [0.05, 3.0] | [0.05, 2.0] | [0.05, 2.0] |
| `jpeg_range` | [30, 95] | [60, 95] | [60, 95] |
| `second_blur_prob` | 0.8 | 0.5 | 0.5 |
| `resize_range2` | [0.3, 1.2] | [0.6, 1.2] | [0.6, 1.2] |
| `noise_range2` | [1, 25] | [1, 12] | [1, 12] |
| `poisson_scale_range2` | [0.05, 2.5] | [0.05, 1.0] | [0.05, 1.0] |
| `jpeg_range2` | [30, 95] | [60, 100] | [60, 100] |
| `blur_sigma` (first stage) | [0.2, 3] | [0.2, 3] | [0.2, 1.5] |
| `blur_sigma2` (second stage) | [0.2, 1.5] | [0.2, 1.5] | [0.2, 1.0] |
| `betag_range` (generalized Gaussian kernels, both stages) | [0.5, 4] | [0.5, 4] | [0.5, 2.0] |
| `betap_range` (plateau kernels, both stages) | [1, 2] | [1, 2] | [1, 1.5] |
| random horizontal flip of the GT | no | no | yes |

## 2. Super-resolve the LR images

Run every SR model below on every LR folder from step 1, 4x, with its default settings and no GT-derived prompt. Each (degradation, SR model) pair gives one restored-image folder of 512x512 images, `SA-Text-HTD/sr/<degradation>/<sr_model>/<img_id>.png`, named like the LR image. That is 12 folders. Step 3 expects `restored_<img_id>.png` by default, so run it with `--filename_pattern "{img_id}.png"`.

Set the degradation once, then run the commands below from the root of each original repo, with the environment and weights set up as described in its README:

```bash
DEG=tair_degradation          # or pasd_degradation, stablesr_degradation
LR=<SA-Text-HTD>/lr/$DEG
SR=<SA-Text-HTD>/sr/$DEG
```

**Parallel and resumable runs.** The original scripts process a whole folder in one go, which
takes very long for 119,495 images. `sr_patches/` has small patches for TAIR, PiSA-SR, SUPIR
and PASD that add `--s` and `--e` (start and end index into the sorted list of LR images, `--e
-1` for the end) and skip images that already exist in the output folder, so you can run one
process per GPU with disjoint ranges and the same output folder, and rerun after an
interruption. We used 4 shards of 29,874 images for TAIR (`--s 0 --e 29874`, `--s 29874 --e
59748`, ...), 16 shards of 7,469 for PiSA-SR and SUPIR and 8 shards of 14,936 for PASD. The
patches also make TAIR read `.png` LR images and save `<img_id>.png` only, make SUPIR save
`<img_id>.png` instead of `<img_id>_0.png`, and make PASD run its captioner on the GPU with
tiled VAE and xformers off, as for our outputs. Each applies to the current upstream file:

```bash
git apply <TGSR>/htd_dataset_preparation/sr_patches/tair.patch     # in TAIR/
git apply <TGSR>/htd_dataset_preparation/sr_patches/pisasr.patch   # in PiSA-SR/
git apply <TGSR>/htd_dataset_preparation/sr_patches/supir.patch    # in SUPIR/
git apply <TGSR>/htd_dataset_preparation/sr_patches/pasd.patch     # in PASD/
```

### TAIR

[TAIR](https://github.com/cvlab-kaist/TAIR) with its released TeReDiff stage-3 checkpoint (the `weights/terediff.pt` of this repo) and the weights from its `download_weights.sh`. Default settings of its `val.py`, where the prompt comes from TeReDiff's own text spotter. It also reads the GT folder (for metrics only), so set in `configs/val/val_terediff.yaml`:

```yaml
dataset:
  gt_img_path: <SA-Text>/images
  lq_img_path: $LR
exp_args:
  resume_ckpt_dir: weights/terediff.pt
  save_val_img_dir: $SR/tair
```

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch val.py \
    --config configs/val/val_terediff.yaml \
    --config_testr testr/configs/TESTR/TESTR_R_50_Polygon.yaml
```

### PiSA-SR

[PiSA-SR](https://github.com/csslc/PiSA-SR) with `pisa_sr.pkl` from its release and Stable Diffusion 2.1 base (we used the `Manojb/stable-diffusion-2-1-base` copy on Hugging Face). Empty prompt, as in the original `test_pisasr.py`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m test_pisasr \
    --pretrained_model_path <stable-diffusion-2-1-base> \
    --pretrained_path preset/models/pisa_sr.pkl \
    --process_size 512 --upscale 4 --default \
    --input_image $LR --output_dir $SR/pisasr
```

### SUPIR

[SUPIR](https://github.com/Fanghua-Yu/SUPIR) with the SUPIR-v0Q checkpoint, with LLaVA-v1.5-13B writing the prompt of each image. Download SDXL base (`sd_xl_base_1.0_0.9vae.safetensors`), `llava-v1.5-13b`, `clip-vit-large-patch14-336`, `clip-vit-large-patch14` and the bigG `open_clip_pytorch_model.bin` as in the SUPIR README, and point `CKPT_PTH.py` and `SDXL_CKPT` and `SUPIR_CKPT_Q` in `options/SUPIR_v0.yaml` to them. We ran one process per GPU, so SUPIR and LLaVA share that GPU.

```bash
CUDA_VISIBLE_DEVICES=0 python -m test \
    --img_dir $LR --save_dir $SR/supir \
    --SUPIR_sign Q --upscale 4
```

### PASD

[PASD](https://github.com/yangxy/PASD) with its released `checkpoint-100000` and Stable Diffusion 1.5. The prompt of each image is a caption from the CoCa captioner (`--high_level_info caption`) plus PASD's default added prompt; all other settings are PASD's defaults.

```bash
CUDA_VISIBLE_DEVICES=0 python test_pasd.py \
    --pretrained_model_path <stable-diffusion-v1-5> \
    --pasd_model_path <PASD>/checkpoint-100000 \
    --high_level_info caption --upscale 4 --process_size 128 \
    --image_path $LR --output_dir $SR/pasd
```

## 3. Crop the text regions

```bash
python htd_dataset_preparation/crop_text_regions.py \
    --sr_folder  <folder with restored_<img_id>.png> \
    --annotation_json <GT annotations json> \
    --output_folder crops/pasd_pasd_degradation
```

| argument | meaning |
|---|---|
| `--sr_folder` | restored images, e.g. `exp_args.save_val_img_dir` of `val.py` (files are named `restored_<img_id>.png`) |
| `--annotation_json` | GT annotations, `{img_id: {"text_instances": [{"bbox": [x1, y1, x2, y2], "text": ...}]}}` (a nested `{"0": {"text_instances": ...}}` is also accepted), such as the SA-Text annotations from TAIR |
| `--output_folder` | all crops go into this one flat folder |
| `--filename_pattern` | restored filename for an annotation key, default `restored_{img_id}.png`; change it if your SR model names its outputs differently |
| `--min_size` | crops smaller than this are padded with white, default 56 |

Each crop is named `<img_id>-crop_<i>_bbox_<x1>_<y1>_<x2>_<y2>_text_<GT text>.jpg`. The next step parses the image id and bbox out of this name, so do not rename the files. Annotation keys whose restored image is missing are skipped with a warning.

## 4. Recognize the text in each crop

Serve a vision-language model behind an OpenAI-compatible endpoint, for example with vLLM:

```bash
vllm serve Qwen/Qwen2.5-VL-72B-Instruct --tensor-parallel-size 4 --port 8000
```

then query it:

```bash
python htd_dataset_preparation/query_llm_text_recognition.py \
    --sr_folder crops/pasd_pasd_degradation \
    --output_path pasd_pasd_degradation_qwen72b_stage1.json
```

| argument | meaning |
|---|---|
| `--sr_folder` | the crop folder from step 3 |
| `--output_path` | results file |
| `--base_url`, `--model`, `--api_key` | endpoint, served model name and key; default `http://localhost:8000/v1`, `Qwen/Qwen2.5-VL-72B-Instruct`, `EMPTY`. Can also be set with `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` |
| `--thread` | concurrent requests, default 100 |
| `--max_retries` | retries per crop, default 5 |

Any other OpenAI-compatible multimodal model works the same way. Pass `--base_url`, `--model` and `--api_key` for it.

Outputs:

- `<output_path>` has one JSON line per crop, `{"filename": ..., "output_str": "<text or N/A>"}`.
- `<output_path minus .json>_reformatted.json` is the label file used for training, `{img_id: {"x1_y1_x2_y2": text or "N/A"}}`. Copy it to `SA-Text-HTD/labels/<degradation>/<sr_model>.json` (see the main README).

The run is resumable. Crops that already have an answer in `--output_path` are skipped, and crops whose requests kept failing are retried when you run the same command again. The summary line reports how many failed.
