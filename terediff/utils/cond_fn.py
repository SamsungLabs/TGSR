"""TGSR readability-weighted guidance: masked MSE toward the SwinIR reference on
non-readable text regions, plus optional MUSIQ / CLIP-IQA terms. Based on DiffBIR's guidance."""
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pyiqa
import torch


class ReadabilityWeightedMSEGuidance:

    def __init__(
        self,
        scale: float,
        t_start: int,
        t_stop: int,
        space: str,
        dist_metric: Sequence[str] = ("mse",),
        dist_metric_weight: Sequence[float] = (1.0,),
        device: str = "cuda",
    ) -> None:
        self.scale = scale * 3000
        self.t_start = t_start
        self.t_stop = t_stop
        self.space = space
        self.dist_metric = list(dist_metric)
        self.dist_metric_weight = list(dist_metric_weight)
        assert len(self.dist_metric) == len(self.dist_metric_weight)
        assert "mse" in self.dist_metric, "the masked MSE term is required"
        assert set(self.dist_metric) <= {"mse", "musiq", "clipiqa"}, self.dist_metric
        if space == "latent":
            assert self.dist_metric == ["mse"], "IQA terms need a decoded image, use latent_rgb"
        self.iqa = {
            name: pyiqa.create_metric(name, device=device, as_loss=True)
            for name in self.dist_metric if name != "mse"
        }
        self.target = None
        self.target_latent = None
        self.readability = None
        self.polys = None

    def load_target(self, target: torch.Tensor) -> None:
        """Set the SwinIR reference in [-1, 1] and reset the mask. Call once per image."""
        self.target = target
        self.target_latent = None
        self.readability = None
        self.polys = None

    def load_readability_info(self, readability: List[int], polys: List[np.ndarray]) -> None:
        """Detector labels (1 = non-readable) and polygons in 512 px image coordinates."""
        self.readability = readability
        self.polys = polys

    def weight_map(self, like: torch.Tensor) -> torch.Tensor:
        """Mask that is 1 inside non-readable polygons, at the resolution of `like`."""
        w = torch.zeros_like(like[:, :1])
        if self.readability is None or self.polys is None or len(self.readability) != len(self.polys):
            return w
        mask = np.zeros((like.shape[2], like.shape[3]), dtype=np.uint8)
        for label, poly in zip(self.readability, self.polys):
            if label != 1:
                continue
            poly = poly.astype(np.int32)
            if self.space != "rgb":
                poly = poly // 8
            cv2.fillPoly(mask, [poly], 1)
        w[:, 0] = torch.from_numpy(mask).to(like.device, like.dtype)
        return w

    def iqa_loss(self, img: torch.Tensor):
        """Negative weighted IQA scores of `img` in [-1, 1]; MUSIQ is rescaled to [0, 1]."""
        loss = 0.0
        for name, metric in self.iqa.items():
            score = metric((img + 1) / 2)
            if name == "musiq":
                score = score / 100.
            loss = loss - score * self.dist_metric_weight[self.dist_metric.index(name)]
        return loss

    def __call__(
        self, pred: torch.Tensor, target: torch.Tensor, pred_rgb: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Return (g, g_rgb, w): the guidance gradient w.r.t. `pred`, w.r.t. the decoded
        `pred_rgb` (None without IQA terms), and the non-readable mask."""
        pred = pred.detach().clone().requires_grad_(True)
        target = target.detach()
        w = self.weight_map(pred)
        with torch.enable_grad():
            loss = ((pred - target).pow(2) * w).mean((1, 2, 3)).sum()
            loss = loss * self.dist_metric_weight[self.dist_metric.index("mse")]
            if self.space == "rgb":
                loss = loss + self.iqa_loss(pred)
        g = -torch.autograd.grad(loss, pred)[0] * self.scale
        g_rgb = None
        if self.space == "latent_rgb" and pred_rgb is not None and self.iqa:
            pred_rgb = pred_rgb.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                rgb_loss = self.iqa_loss(pred_rgb)
            g_rgb = -torch.autograd.grad(rgb_loss, pred_rgb)[0] * self.scale
        return g, g_rgb, w
