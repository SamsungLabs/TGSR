"""Model, data and run setup shared by val.py and train_detector.py."""
import os
import sys
import argparse
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

from terediff.model import ControlLDM, SwinIR
from terediff.utils.common import instantiate_from_config
from terediff.dataset.sa_text_htd import collate_fn_real


def load_experiment_settings(cfg):
    """Create the checkpoint directory of a training run and start wandb if configured."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{cfg.exp_args.finetuning_method}_bs{cfg.train.batch_size}_lr{cfg.train.learning_rate}_{timestamp}"
    ckpt_dir = os.path.join(cfg.train.exp_dir, exp_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    if cfg.log_args.log_tool == 'wandb':
        import wandb
        wandb.login(key=cfg.log_args.wandb_key)
        wandb.init(project=cfg.log_args.wandb_proj_name, name=exp_name,
                   config=argparse.Namespace(**OmegaConf.to_container(cfg, resolve=True)))
    return ckpt_dir, exp_name


def load_data(cfg):
    train_ds = instantiate_from_config(cfg.dataset.train)
    val_ds = instantiate_from_config(cfg.dataset.val)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, num_workers=cfg.train.num_workers,
                              shuffle=True, drop_last=True, pin_memory=True, collate_fn=collate_fn_real)
    val_loader = DataLoader(val_ds, batch_size=cfg.val.batch_size, num_workers=cfg.val.num_workers,
                            shuffle=False, drop_last=True, pin_memory=True, collate_fn=collate_fn_real)
    return train_ds, val_ds, train_loader, val_loader


def build_testr(args, cfg):
    """TESTR text spotter, with the TGSR heads switched on per cfg.exp_args."""
    sys.path.append(os.path.join(os.getcwd(), 'testr'))
    from testr.adet.modeling.transformer_detector import TransformerDetector
    from testr.adet.config import get_cfg
    config_testr = get_cfg()
    config_testr.merge_from_file(args.config_testr)
    config_testr.MODEL.TRANSFORMER.ENABLE_CONFIDENCE_HEAD = bool(cfg.exp_args.get('enable_confidence_head', False))
    config_testr.MODEL.TRANSFORMER.ENABLE_TEXT_READABILITY = bool(cfg.exp_args.get('enable_text_readability', False))
    config_testr.freeze()
    return TransformerDetector(config_testr)


def load_model(device, args, cfg, verbose=True):
    """TeReDiff (ControlLDM, SwinIR, TESTR), with weights from cfg.exp_args.resume_ckpt_dir."""
    cldm: ControlLDM = instantiate_from_config(cfg.model.cldm)
    sd = torch.load(cfg.train.sd_path, map_location="cpu")["state_dict"]
    unused, missing = cldm.load_pretrained_sd(sd)
    if verbose:
        print(f"load pretrained SD weight from {cfg.train.sd_path}\n"
              f"unused weights: {unused}\nmissing weights: {missing}")
    if cfg.train.resume:
        cldm.load_controlnet_from_ckpt(torch.load(cfg.train.resume, map_location="cpu"))
        if verbose:
            print(f"load controlnet weight from {cfg.train.resume}")
    else:
        cldm.load_controlnet_from_unet()

    swinir: SwinIR = instantiate_from_config(cfg.model.swinir)
    sd = torch.load(cfg.train.swinir_path, map_location="cpu")
    if "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    swinir.load_state_dict(sd, strict=True)
    for p in swinir.parameters():
        p.requires_grad = False
    if verbose:
        print(f"load SwinIR from {cfg.train.swinir_path}")

    testr = build_testr(args, cfg)
    if cfg.exp_args.get('testr_ckpt_dir'):
        ckpt = torch.load(cfg.exp_args.testr_ckpt_dir, map_location="cpu")
        result = testr.load_state_dict(ckpt['model'], strict=False)
        if verbose:
            print(f"load TESTR from {cfg.exp_args.testr_ckpt_dir}\n"
                  f"missing keys: {result.missing_keys}\nunexpected keys: {result.unexpected_keys}")

    models = {
        'cldm': cldm.train().to(device),
        'swinir': swinir.eval().to(device),
        'testr': testr.train().to(device),
    }

    if cfg.exp_args.get('resume_ckpt_dir'):
        ckpt = torch.load(cfg.exp_args.resume_ckpt_dir, map_location="cpu")
        for name, model in models.items():
            if name not in ckpt:
                print(f"Warning: {cfg.exp_args.resume_ckpt_dir} has no entry for {name}")
                continue
            missing, unexpected = model.load_state_dict(ckpt[name], strict=False)
            if verbose:
                print(f"load {name} from {cfg.exp_args.resume_ckpt_dir} | "
                      f"missing keys: {len(missing)} | unexpected keys: {len(unexpected)}")
    return models


def load_detector(device, args, cfg):
    """TGSR hallucinated-text detector, loaded from cfg.exp_args.detector_ckpt_dir."""
    detector = build_testr(args, cfg)
    ckpt = torch.load(cfg.exp_args.detector_ckpt_dir, map_location="cpu", mmap=True)
    detector.load_state_dict(ckpt['testr'], strict=True)
    return detector.eval().to(device)


def set_training_params(models, cfg, verbose=True):
    """Train the TESTR head only; the TeReDiff backbone stays frozen."""
    assert cfg.exp_args.finetuning_method == 'text_spotting_module', cfg.exp_args.finetuning_method
    train_params = []
    for name, model in models.items():
        for param in model.parameters():
            param.requires_grad = name == 'testr'
            if param.requires_grad:
                train_params.append(param)
    if verbose:
        print(f"trainable parameters (testr): {sum(p.numel() for p in train_params):,}")
    return train_params
