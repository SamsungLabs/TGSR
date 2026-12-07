"""Train the TGSR hallucinated-text detector on SA-Text-HTD, with the TeReDiff backbone frozen."""
from argparse import ArgumentParser

import cv2
import numpy as np
import pyiqa
import torch
import wandb
from tqdm import tqdm
from einops import rearrange
from omegaconf import OmegaConf
from accelerate import Accelerator
from accelerate.utils import set_seed, DistributedDataParallelKwargs

import initialize
from terediff.sampler import SpacedSampler
from terediff.model import ControlLDM, Diffusion
from terediff.dataset.utils import decode
from terediff.utils.common import instantiate_from_config, to, log_txt_as_img

METRICS = {'psnr': 'psnr', 'ssim': 'ssimc', 'lpips': 'lpips', 'dists': 'dists',
           'niqe': 'niqe', 'musiq': 'musiq', 'maniqa': 'maniqa', 'clipiqa': 'clipiqa'}


def unpack_batch(batch, transform, device):
    """SR image in [-1, 1] and LR in [0, 1] as b c h w, plus the annotations."""
    to(batch, device)
    sr, lr, prompt, texts, boxes, polys, text_encs, img_name, confidence_mask, bbox_labels = transform(batch)
    sr = rearrange(sr, "b h w c -> b c h w").contiguous().float()
    lr = rearrange(lr, "b h w c -> b c h w").contiguous().float()
    return sr, lr, prompt, boxes, polys, text_encs, confidence_mask, bbox_labels


def make_targets(boxes, polys, text_encs, bbox_labels, confidence_mask, device):
    """TESTR targets: class 0 (text) for every box, readability 1 = non-readable."""
    targets = []
    for i in range(len(boxes)):
        targets.append({
            'labels': torch.tensor([0] * len(boxes[i]), device=device),
            'readability': torch.tensor(bbox_labels[i], device=device),
            'boxes': torch.tensor(boxes[i], device=device),
            'texts': text_encs[i],
            'ctrl_points': polys[i],
            'confidence_mask': confidence_mask[i],
        })
    return targets


@torch.no_grad()
def unet_features(cldm, swinir, sr, lr, prompt):
    """Multi-scale U-Net features of the SR image at t=0, conditioned on the cleaned LR."""
    clean = swinir(lr)
    cond = cldm.prepare_condition(clean, prompt)
    z = cldm.vae_encode(sr, sample=False)
    t = torch.full((1,), 0, device=sr.device, dtype=torch.long)
    _, feats = cldm(z, t, cond)
    return feats


def draw_instances(img, instances):
    """Polygons and transcriptions on a [0, 1] c h w image; green = readable, red = non-readable."""
    img = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8).copy()
    for j in range(len(instances.polygons)):
        pts = instances.polygons[j].view(16, 2).cpu().numpy().astype(np.int32)
        text = decode(instances.recs[j])
        if instances.has('readability'):
            score, label = instances.readability[j].max(-1)
            color = (0, 255, 0) if label == 0 else (255, 0, 0)
            text = f"{text}, {'readable' if label == 0 else 'non-readable'}, {score:.2f}"
        else:
            color = (255, 255, 0)
        cv2.polylines(img, [pts], True, color, 2)
        cv2.putText(img, text, (pts[0][0], pts[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return img


def validate(cfg, accelerator, models, sampler, val_loader, val_batch_transform, metrics, gen, device, log_wandb):
    """Sample the frozen TeReDiff on the val images, score the detector's losses on the
    U-Net features at exp_args.unet_feat_sampling_timestep and log SR metrics."""
    cldm, swinir, testr = models['cldm'], models['swinir'], models['testr']
    for model in models.values():
        model.eval()
    gen.manual_seed(25)
    M = cfg.val.log_num_val_img
    scores = {k: [] for k in metrics}
    for val_idx, batch in enumerate(val_loader):
        sr, lr, prompt, boxes, polys, text_encs, confidence_mask, bbox_labels = unpack_batch(batch, val_batch_transform, device)
        with torch.no_grad():
            clean = swinir(lr)
            cond = cldm.prepare_condition(clean, prompt)
            cond = {k: v[:M] for k, v in cond.items()}
            noise = torch.randn((M, 4, 64, 64), generator=gen, device=device, dtype=torch.float32)
            z, sampled_feats = sampler.sample(
                model=cldm,
                device=device,
                steps=50,
                x_size=(M, 4, sr.shape[2] // 8, sr.shape[3] // 8),
                cond=cond,
                uncond=None,
                cfg_scale=1.0,
                x_T=noise,
                progress=accelerator.is_main_process,
                cfg=cfg,
            )
            restored = torch.clamp((cldm.vae_decode(z) + 1) / 2, 0, 1)
            gt = torch.clamp((sr[:M] + 1) / 2, 0, 1)
            for k, metric in metrics.items():
                scores[k].append(torch.mean(metric(restored, gt)).item())
            targets = make_targets(boxes[:M], polys[:M], text_encs[:M], bbox_labels[:M], confidence_mask[:M], device)
            for step, timestep, feats in sampled_feats:
                loss_dict, results, _ = testr(feats, targets)
                if accelerator.is_main_process and log_wandb:
                    wandb.log({f'sampling_val_LOSS_step{step}_t{timestep}/{k}': v.item() for k, v in loss_dict.items()})
                    wandb.log({f'sampling_val_VIS_step{step}_t{timestep}/{val_idx}_poly{i}': wandb.Image(draw_instances(restored[i], results[i]))
                               for i in range(M)})
        if accelerator.is_main_process and log_wandb:
            wandb.log({
                f'sampling_val_FINAL_VIS/{val_idx}_lq_clean_sampled_sr': wandb.Image(torch.cat([lr[:M], clean[:M], restored, gt], dim=3)),
                f'sampling_val_FINAL_VIS/{val_idx}_prompt': wandb.Image(log_txt_as_img((256, 256), prompt[:M])),
            })
    if accelerator.is_main_process and log_wandb:
        wandb.log({f'sampling_val_METRIC/{k}': float(np.mean(v)) for k, v in scores.items()})
    for model in models.values():
        model.train()


def main(args):
    accelerator = Accelerator(split_batches=False,
                              kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    set_seed(25, device_specific=True)
    device = accelerator.device
    gen = torch.Generator(device)
    cfg = OmegaConf.load(args.config)
    log_wandb = cfg.log_args.log_tool == 'wandb'

    ckpt_dir, exp_name = None, None
    if accelerator.is_main_process:
        ckpt_dir, exp_name = initialize.load_experiment_settings(cfg)
    train_ds, val_ds, train_loader, val_loader = initialize.load_data(cfg)
    train_batch_transform = instantiate_from_config(cfg.train_batch_transform)
    val_batch_transform = instantiate_from_config(cfg.val_batch_transform)

    models = initialize.load_model(device, args, cfg, verbose=accelerator.is_main_process)
    train_params = initialize.set_training_params(models, cfg, verbose=accelerator.is_main_process)
    opt = torch.optim.AdamW(train_params, lr=cfg.train.learning_rate)
    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion).to(device)
    sampler = SpacedSampler(diffusion.betas, diffusion.parameterization, rescale_cfg=False)

    # Only the TESTR head trains, so only it is DDP-wrapped; the frozen backbone runs on
    # every rank as a plain module.
    models['testr'] = accelerator.prepare(models['testr'])
    opt, train_loader, val_loader = accelerator.prepare(opt, train_loader, val_loader)
    cldm: ControlLDM = models['cldm']
    swinir = models['swinir']
    metrics = {k: pyiqa.create_metric(v, device=device) for k, v in METRICS.items()}

    if accelerator.is_main_process:
        print(f"experiment: {exp_name}\ncheckpoints: {ckpt_dir}\n"
              f"train images: {len(train_ds):,}, val images: {len(val_ds):,}\n"
              f"steps: {cfg.train.train_steps}, batch size: {cfg.train.batch_size}, "
              f"lr: {cfg.train.learning_rate}, ocr_loss_weight: {cfg.exp_args.ocr_loss_weight}")

    max_steps = cfg.train.train_steps
    global_step, epoch = 0, 0
    running = {}
    while global_step < max_steps:
        pbar = tqdm(total=len(train_loader), disable=not accelerator.is_main_process, unit="batch")
        for batch in train_loader:
            sr, lr, prompt, boxes, polys, text_encs, confidence_mask, bbox_labels = unpack_batch(batch, train_batch_transform, device)
            feats = unet_features(cldm, swinir, sr, lr, prompt)
            targets = make_targets(boxes, polys, text_encs, bbox_labels, confidence_mask, device)
            loss_dict, _, _ = models['testr'](feats, targets)
            loss = cfg.exp_args.ocr_loss_weight * sum(loss_dict.values())

            opt.zero_grad()
            accelerator.backward(loss)
            opt.step()
            accelerator.wait_for_everyone()
            global_step += 1
            for k, v in loss_dict.items():
                running.setdefault(k, []).append(v.item())
            running.setdefault('total', []).append(loss.item())
            pbar.update(1)
            pbar.set_description(f"Epoch {epoch:04d}, Step {global_step:07d}, Loss {loss.item():.6f}")

            if global_step % cfg.train.log_loss_every == 0:
                avg = {k: accelerator.reduce(torch.tensor(np.mean(v), device=device), reduction="mean").item()
                       for k, v in running.items()}
                running = {}
                if accelerator.is_main_process:
                    print(f"step {global_step}: " + ", ".join(f"{k} {v:.4f}" for k, v in avg.items()))
                    if log_wandb:
                        wandb.log({'global_step': global_step, 'epoch': epoch, 'learning_rate': opt.param_groups[0]['lr'],
                                   **{f'train_loss/{k}': v for k, v in avg.items()}})

            if global_step % cfg.train.ckpt_every == 0 and accelerator.is_main_process:
                torch.save({'testr': accelerator.unwrap_model(models['testr']).state_dict()},
                           f"{ckpt_dir}/{global_step:07d}.pt")

            if global_step % cfg.val.log_image_every == 0 or global_step == 1:
                validate(cfg, accelerator, models, sampler, val_loader, val_batch_transform, metrics, gen, device, log_wandb)

            accelerator.wait_for_everyone()
            if global_step == max_steps:
                break
        pbar.close()
        epoch += 1


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--config_testr", type=str, default="testr/configs/TESTR/TESTR_R_50_Polygon.yaml")
    args = parser.parse_args()
    main(args)
