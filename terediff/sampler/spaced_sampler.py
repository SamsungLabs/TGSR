from typing import Optional, Tuple, Dict, Literal

import torch
import numpy as np
from tqdm import tqdm

from .sampler import Sampler
from ..model.gaussian_diffusion import extract_into_tensor
from ..model.cldm import ControlLDM
from terediff.dataset.utils import decode


# https://github.com/openai/guided-diffusion/blob/main/guided_diffusion/respace.py
def space_timesteps(num_timesteps, section_counts):
    """
    Create a list of timesteps to use from an original diffusion process,
    given the number of timesteps we want to take from equally-sized portions
    of the original process.
    For example, if there's 300 timesteps and the section counts are [10,15,20]
    then the first 100 timesteps are strided to be 10 timesteps, the second 100
    are strided to be 15 timesteps, and the final 100 are strided to be 20.
    If the stride is a string starting with "ddim", then the fixed striding
    from the DDIM paper is used, and only one section is allowed.
    :param num_timesteps: the number of diffusion steps in the original
                          process to divide up.
    :param section_counts: either a list of numbers, or a string containing
                           comma-separated numbers, indicating the step count
                           per section. As a special case, use "ddimN" where N
                           is a number of steps to use the striding from the
                           DDIM paper.
    :return: a set of diffusion steps from the original process to use.
    """
    if isinstance(section_counts, str):
        if section_counts.startswith("ddim"):
            desired_count = int(section_counts[len("ddim") :])
            for i in range(1, num_timesteps):
                if len(range(0, num_timesteps, i)) == desired_count:
                    return set(range(0, num_timesteps, i))
            raise ValueError(
                f"cannot create exactly {num_timesteps} steps with an integer stride"
            )
        section_counts = [int(x) for x in section_counts.split(",")]
    size_per = num_timesteps // len(section_counts)
    extra = num_timesteps % len(section_counts)
    start_idx = 0
    all_steps = []
    for i, section_count in enumerate(section_counts):
        size = size_per + (1 if i < extra else 0)
        if size < section_count:
            raise ValueError(
                f"cannot divide section of {size} steps into {section_count}"
            )
        if section_count <= 1:
            frac_stride = 1
        else:
            frac_stride = (size - 1) / (section_count - 1)
        cur_idx = 0.0
        taken_steps = []
        for _ in range(section_count):
            taken_steps.append(start_idx + round(cur_idx))
            cur_idx += frac_stride
        all_steps += taken_steps
        start_idx += size
    return set(all_steps)


def read_instances(instances, non_readable_thr):
    """Unpack one image's TESTR output into texts, polygons, readability and scores."""
    texts, polys, readability, scores = [], [], [], []
    for j in range(len(instances.polygons)):
        polys.append(instances.polygons[j].view(16, 2).cpu().numpy().astype(np.int32))
        texts.append(decode(instances.recs[j]))
        scores.append(instances.scores[j].item())
        if instances.has("readability"):
            p = instances.readability[j][1].item()
            readability.append((p, int(p >= non_readable_thr)))
        else:
            readability.append((-1, -1))
    return texts, polys, readability, scores


class SpacedSampler(Sampler):

    def make_schedule(self, num_steps: int) -> None:
        used_timesteps = space_timesteps(self.num_timesteps, str(num_steps))
        betas = []
        last_alpha_cumprod = 1.0
        for i, alpha_cumprod in enumerate(self.training_alphas_cumprod):
            if i in used_timesteps:
                betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
        self.timesteps = np.array(
            sorted(list(used_timesteps)), dtype=np.int32
        )  # e.g. [0, 10, 20, ...]

        betas = np.array(betas, dtype=np.float64)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

        sqrt_recip_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / alphas_cumprod - 1)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        if len(posterior_variance) > 1:
            posterior_log_variance_clipped = np.log(
                np.append(posterior_variance[1], posterior_variance[1:])
            )
        else:
            posterior_log_variance_clipped = np.log(
                np.append(posterior_variance[0], posterior_variance[0])
            )
        posterior_mean_coef1 = (
            betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod)
        )

        self.register("sqrt_alphas_cumprod", np.sqrt(alphas_cumprod))
        self.register("sqrt_one_minus_alphas_cumprod", np.sqrt(1 - alphas_cumprod))
        self.register("sqrt_recip_alphas_cumprod", sqrt_recip_alphas_cumprod)
        self.register("sqrt_recipm1_alphas_cumprod", sqrt_recipm1_alphas_cumprod)
        self.register("posterior_variance", posterior_variance)
        self.register("posterior_log_variance_clipped", posterior_log_variance_clipped)
        self.register("posterior_mean_coef1", posterior_mean_coef1)
        self.register("posterior_mean_coef2", posterior_mean_coef2)

    def q_posterior_mean_variance(
        self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor]:
        mean = (
            extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        variance = extract_into_tensor(self.posterior_variance, t, x_t.shape)
        return mean, variance

    def _predict_xstart_from_eps(
        self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
    ) -> torch.Tensor:
        return (
            extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_xstart_from_v(
        self, x_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_t.shape) * x_t
            - extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * v
        )

    def apply_cond_fn(
        self,
        model: ControlLDM,
        pred_x0: torch.Tensor,
        t: torch.Tensor,
        index: torch.Tensor,
        cond_fn,
        cfg,
    ) -> torch.Tensor:
        """One TGSR guidance step on the x0 estimate."""
        t_now = int(t[0].item()) + 1
        if not (cond_fn.t_stop < t_now < cond_fn.t_start):
            return pred_x0
        grad_rescale = 1 / extract_into_tensor(self.posterior_mean_coef1, index, pred_x0.shape)
        if cond_fn.space == "rgb":
            with torch.enable_grad():
                pred_x0_rg = pred_x0.detach().clone().requires_grad_(True)
                pred_rgb = model.vae_decode(pred_x0_rg)
            g_rgb, _, w = cond_fn(pred_rgb, cond_fn.target)
            pred_rgb.backward(g_rgb)
            delta = pred_x0_rg.grad
        else:
            if cond_fn.target_latent is None:
                cond_fn.target_latent = model.vae_encode(cond_fn.target, sample=False)
            pred_rgb = None
            if cond_fn.space == "latent_rgb" and cond_fn.iqa:
                iqa_every_k = cfg.exp_args.get("iqa_every_k", 0)
                if iqa_every_k <= 1 or int(index[0].item()) % iqa_every_k == 0:
                    with torch.enable_grad():
                        pred_x0_rg = pred_x0.detach().clone().requires_grad_(True)
                        pred_rgb = model.vae_decode(pred_x0_rg)
            delta, g_rgb, w = cond_fn(pred_x0, cond_fn.target_latent, pred_rgb)
            if g_rgb is not None:
                pred_rgb.backward(g_rgb)
                delta = delta + pred_x0_rg.grad
        scale = cfg.exp_args.get("grad_scale", 1)
        empty_mask_scale = cfg.exp_args.get("empty_mask_grad_scale", None)
        if empty_mask_scale is not None and w.abs().sum() == 0:
            scale = empty_mask_scale
        delta = delta / (delta.norm(p=2) + 1e-6)
        return pred_x0 + delta * grad_rescale * scale

    def apply_model(
        self,
        model: ControlLDM,
        x: torch.Tensor,
        model_t: torch.Tensor,
        cond: Dict[str, torch.Tensor],
        uncond: Optional[Dict[str, torch.Tensor]],
        cfg_scale: float,
    ) -> torch.Tensor:
        if uncond is None or cfg_scale == 1.0:
            model_output = model(x, model_t, cond)
        else:
            model_cond = model(x, model_t, cond)
            model_uncond = model(x, model_t, uncond)
            model_output = model_uncond + cfg_scale * (model_cond - model_uncond)
        return model_output

    @torch.no_grad()
    def p_sample(
        self,
        model: ControlLDM,
        x: torch.Tensor,
        model_t: torch.Tensor,
        t: torch.Tensor,
        cond: Dict[str, torch.Tensor],
        uncond: Optional[Dict[str, torch.Tensor]],
        cfg_scale: float,
        cond_fn=None,
        cfg=None,
    ) -> torch.Tensor:
        # predict x_0
        model_output, extracted_feats = self.apply_model(model, x, model_t, cond, uncond, cfg_scale)
        if self.parameterization == "eps":
            pred_x0 = self._predict_xstart_from_eps(x, t, model_output)
        else:
            pred_x0 = self._predict_xstart_from_v(x, t, model_output)
        # apply conditional function if provided
        if cond_fn is not None:
            pred_x0 = self.apply_cond_fn(model, pred_x0, model_t, t, cond_fn, cfg)
        # calculate mean and variance of next state
        mean, variance = self.q_posterior_mean_variance(pred_x0, x, t)
        # sample next state
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        x_prev = mean + nonzero_mask * torch.sqrt(variance) * noise
        return x_prev, pred_x0, extracted_feats

    @torch.no_grad()
    def sample(
        self,
        model: ControlLDM,
        device: str,
        steps: int,
        x_size: Tuple[int],
        cond: Dict[str, torch.Tensor],
        uncond: Dict[str, torch.Tensor],
        cfg_scale: float,
        tiled: bool = False,
        tile_size: int = -1,
        tile_stride: int = -1,
        x_T: torch.Tensor | None = None,
        progress: bool = True,
        cfg=None,
        cond_fn=None,
    ) -> torch.Tensor:
        """TeReDiff sampling with a fixed prompt; also returns U-Net features for detector validation."""
        self.make_schedule(steps)
        self.to(device)

        if x_T is None:
            x_T = torch.randn(x_size, device=device, dtype=torch.float32)

        x = x_T
        timesteps = np.flip(self.timesteps)
        total_steps = len(self.timesteps)
        iterator = tqdm(timesteps, total=total_steps, disable=not progress)
        bs = x_size[0]

        sampling_steps = cfg.exp_args['unet_feat_sampling_timestep']
        sampled_unet_feats = []

        for i, current_timestep in enumerate(iterator):
            model_t = torch.full((bs,), current_timestep, device=device, dtype=torch.long)
            t = torch.full((bs,), total_steps - i - 1, device=device, dtype=torch.long)
            cur_cfg_scale = self.get_cfg_scale(cfg_scale, current_timestep)
            x, _, extracted_feats = self.p_sample(
                model,
                x,
                model_t,
                t,
                cond,
                uncond,
                cur_cfg_scale,
                cond_fn,
                cfg
            )
            if i + 1 in sampling_steps:
                sampled_unet_feats.append((i + 1, current_timestep, extracted_feats))

        return x, sampled_unet_feats

    @torch.no_grad()
    def val_sample(
        self,
        model: ControlLDM,
        device: str,
        steps: int,
        x_size: Tuple[int],
        cond: Dict[str, torch.Tensor],
        uncond: Dict[str, torch.Tensor],
        cfg_scale: float,
        x_T: torch.Tensor | None = None,
        progress: bool = True,
        cfg=None,
        ts_model=None,
        cond_fn=None,
        detector=None,
    ) -> torch.Tensor:
        """TeReDiff sampling with recursive OCR prompting, plus TGSR guidance if cond_fn is
        given. The detector, if given, provides the guidance mask instead of ts_model."""
        self.make_schedule(steps)
        self.to(device)

        if x_T is None:
            x_T = torch.randn(x_size, device=device, dtype=torch.float32)

        x = x_T
        timesteps = np.flip(self.timesteps)
        total_steps = len(self.timesteps)
        iterator = tqdm(timesteps, total=total_steps, disable=not progress)
        bs = x_size[0]

        assert ts_model is not None, "Text-spotting model must be provided for validation sampling."
        non_readable_thr = cfg.exp_args.get("testr_non_readable_thr", 0.3)

        ts_results = []
        for i, current_timestep in enumerate(iterator):
            model_t = torch.full((bs,), current_timestep, device=device, dtype=torch.long)
            t = torch.full((bs,), total_steps - i - 1, device=device, dtype=torch.long)
            cur_cfg_scale = self.get_cfg_scale(cfg_scale, current_timestep)
            x, pred_x0, extracted_feats = self.p_sample(
                model, x, model_t, t, cond, uncond, cur_cfg_scale, cond_fn, cfg
            )

            _, spotted, _ = ts_model(extracted_feats, None, "VAL", "sigmoid")
            texts, polys, readability, scores = read_instances(spotted[0], non_readable_thr)
            prompt_texts = texts
            if detector is not None:
                _, detected, _ = detector(extracted_feats, None, "VAL", "sigmoid")
                texts, polys, readability, scores = read_instances(detected[0], non_readable_thr)
            if cond_fn is not None:
                cond_fn.load_readability_info([label for _, label in readability], polys)

            caption = ", ".join(f'"{txt}"' for txt in prompt_texts)
            if cfg.exp_args.prompt_style == "CAPTION":
                pred_prompt = f"A realistic scene where the texts {caption} appear clearly on signs, boards, buildings, or other objects."
            else:
                pred_prompt = caption
            cond["c_txt"] = model.clip.encode(pred_prompt)  # b 77 1024

            ts_results.append(
                dict(
                    timestep=current_timestep,
                    pred_texts=texts,
                    prompt_texts=prompt_texts,
                    pred_prompt=pred_prompt,
                    pred_polys=polys,
                    pred_readability=readability,
                    pred_scores=scores,
                )
            )

        return x, ts_results
