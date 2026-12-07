"""TGSR inference and pyiqa metrics on paired LQ / HQ images. Multi-GPU via --shard-index / --num-shards."""
import os
import sys
import json
import shutil
import argparse

import numpy as np
import pyiqa
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm
from omegaconf import OmegaConf
from accelerate.utils import set_seed

import initialize
from terediff.model import ControlLDM, Diffusion
from terediff.sampler import SpacedSampler
from terediff.utils.common import instantiate_from_config
from terediff.utils.cond_fn import ReadabilityWeightedMSEGuidance

METRICS = ['psnr', 'ssim', 'lpips', 'dists', 'niqe', 'musiq', 'maniqa', 'clipiqa']
PYIQA_NAMES = {'ssim': 'ssimc'}


def print_metrics(title, means):
    print(f"\n{'=' * 60}\n  {title}")
    for k in METRICS:
        print(f"  {k.upper():<9}{means[k]:.4f}")
    print(f"{'=' * 60}\n")


def aggregate_metrics(output_dir, num_shards):
    """Merge metrics_shard_*.json into metrics_aggregated.json and print the means."""
    all_metrics = {k: [] for k in METRICS}
    found = 0
    for shard_idx in range(num_shards):
        path = os.path.join(output_dir, f'metrics_shard_{shard_idx}.json')
        if not os.path.exists(path):
            print(f"[Aggregate] {path} not found, skipping.")
            continue
        with open(path) as f:
            shard = json.load(f)
        for k in METRICS:
            all_metrics[k].extend(shard.get(k, []))
        found += 1
    if found == 0:
        print(f"[Aggregate] No shard metric files found in {output_dir}")
        return
    means = {k: float(np.mean(v)) if v else float('nan') for k, v in all_metrics.items()}
    print_metrics(f"Aggregated ({found}/{num_shards} shards, {len(all_metrics['psnr'])} images)", means)
    with open(os.path.join(output_dir, 'metrics_aggregated.json'), 'w') as f:
        json.dump({
            'mean': means,
            'num_shards': found,
            'total_shards': num_shards,
            'per_metric_counts': {k: len(v) for k, v in all_metrics.items()},
        }, f, indent=2)


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(('.jpg', '.png')))


def main(cfg, args):
    shard_index, num_shards = args.shard_index, args.num_shards
    device = torch.device('cuda')
    seed = cfg.exp_args.get("seed", 25)
    set_seed(seed)
    gen = torch.Generator(device)

    save_dir = cfg.exp_args.save_val_img_dir
    os.makedirs(save_dir, exist_ok=True)
    if shard_index == 0:
        shutil.copy2(args.config, os.path.join(save_dir, 'config.yaml'))

    gt_paths = list_images(cfg.dataset.gt_img_path)
    lq_paths = list_images(cfg.dataset.lq_img_path)
    assert len(gt_paths) == len(lq_paths), (len(gt_paths), len(lq_paths))
    total = len(gt_paths)
    gt_paths = gt_paths[shard_index::num_shards]
    lq_paths = lq_paths[shard_index::num_shards]
    print(f"[Shard {shard_index}/{num_shards}] {len(gt_paths)}/{total} images")

    models = initialize.load_model(device, args, cfg)
    for model in models.values():
        model.eval()
    cldm: ControlLDM = models['cldm']
    detector = None
    if cfg.exp_args.get("detector_ckpt_dir"):
        detector = initialize.load_detector(device, args, cfg)

    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion).to(device)
    sampler = SpacedSampler(diffusion.betas, diffusion.parameterization, rescale_cfg=False)
    cond_fn = None
    if cfg.exp_args.use_conditional_guidance:
        cond_fn = ReadabilityWeightedMSEGuidance(
            scale=cfg.exp_args.guidance_scale,
            t_start=cfg.exp_args.guidance_t_start,
            t_stop=cfg.exp_args.guidance_t_stop,
            space=cfg.exp_args.guidance_space,
            dist_metric=cfg.exp_args.get("dist_metric", ["mse"]),
            dist_metric_weight=cfg.exp_args.get("dist_metric_weight", [1.0]),
            device=device,
        )

    metrics = {k: pyiqa.create_metric(PYIQA_NAMES.get(k, k), device=device) for k in METRICS}
    results = {k: [] for k in METRICS}

    def record(restored, gt):
        for k, metric in metrics.items():
            results[k].append(torch.mean(metric(restored, gt)).item())

    preprocess_gt = T.Compose([
        T.Resize(size=(512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    preprocess_lq = T.Compose([
        T.Resize(size=(512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
    ])

    gen.manual_seed(seed)
    for idx, (gt_path, lq_path) in enumerate(tqdm(zip(gt_paths, lq_paths), total=len(gt_paths), desc=f'Shard {shard_index}')):
        if args.limit and idx == args.limit:
            break
        img_id = os.path.splitext(os.path.basename(gt_path))[0]
        assert img_id == os.path.splitext(os.path.basename(lq_path))[0], (gt_path, lq_path)
        out_path = os.path.join(save_dir, f'restored_{img_id}.png')
        gt = preprocess_gt(Image.open(gt_path).convert('RGB')).unsqueeze(0).to(device)
        gt = torch.clamp((gt + 1) / 2, 0, 1)

        if args.skip_existing and os.path.exists(out_path):
            restored = TF.to_tensor(Image.open(out_path).convert('RGB')).unsqueeze(0).to(device)
            record(restored, gt)
            continue

        lq = preprocess_lq(Image.open(lq_path).convert('RGB')).unsqueeze(0).to(device)
        torch.cuda.empty_cache()
        with torch.no_grad():
            clean = models['swinir'](lq)
            cond = cldm.prepare_condition(clean, [""])
            noise = torch.randn((1, 4, 64, 64), generator=gen, device=device, dtype=torch.float32)
            if cond_fn is not None:
                cond_fn.load_target(clean * 2 - 1)
            z, ts_results = sampler.val_sample(
                model=cldm,
                device=device,
                steps=50,
                x_size=(1, 4, 64, 64),
                cond=cond,
                uncond=None,
                cfg_scale=1.0,
                x_T=noise,
                progress=True,
                cfg=cfg,
                ts_model=models['testr'],
                cond_fn=cond_fn,
                detector=detector,
            )
            restored = torch.clamp((cldm.vae_decode(z) + 1) / 2, 0, 1)
        TF.to_pil_image(restored.squeeze(0).cpu()).save(out_path)
        record(restored, gt)

    means = {k: float(np.mean(v)) if v else float('nan') for k, v in results.items()}
    print_metrics(f"[Shard {shard_index}/{num_shards}] {len(results['psnr'])} images", means)
    metrics_path = os.path.join(save_dir, f'metrics_shard_{shard_index}.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f)
    print(f"[Shard {shard_index}] Saved metrics to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TGSR inference")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--config_testr", type=str, default="testr/configs/TESTR/TESTR_R_50_Polygon.yaml")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="0-based index of this shard; run one process per GPU")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Merge the existing metrics_shard_*.json files, no inference")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Score existing restored_*.png files instead of regenerating them")
    parser.add_argument("--limit", type=int, default=0,
                        help="Stop after this many images per shard (0 = all)")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)

    if args.aggregate_only:
        aggregate_metrics(cfg.exp_args.save_val_img_dir, args.num_shards)
        sys.exit(0)
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError(f"--shard-index must be in [0, {args.num_shards}), got {args.shard_index}")
    main(cfg, args)
