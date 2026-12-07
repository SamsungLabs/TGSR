"""Degrade the SA-Text GT images 4x into LR images with the Real-ESRGAN pipeline.

Adapted from SeeSR's utils_data/make_paired_data.py. One run produces the LR folder of one degradation setting
(--preset), which is `lr/<degradation>/` in the SA-Text-HTD layout:

    tair      SeeSR / DiffBIR degradation parameters
    pasd      PASD degradation parameters
    stablesr  PASD degradation parameters, StableSR's milder blur kernels, and the GT is randomly flipped
              horizontally before degrading

The random choices of the degradation (resize direction and mode, Gaussian or Poisson noise, order of the last
steps) are drawn once per batch, so --batch_size changes how diverse the degradations are.
"""
import argparse
import math
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from terediff.dataset.degradation import (
    circular_lowpass_kernel,
    random_add_gaussian_noise_pt,
    random_add_poisson_noise_pt,
    random_mixed_kernels,
)
from terediff.dataset.diffjpeg import DiffJPEG
from terediff.dataset.utils import USMSharp, augment, filter2D

SCALE = 4

# resize_prob is (up, down, keep); *2 entries belong to the second degradation stage
SEESR_DEGRADATION = dict(
    resize_prob=[0.2, 0.7, 0.1], resize_range=[0.15, 1.5],
    noise_range=[1, 30], poisson_scale_range=[0.05, 3.0], jpeg_range=[30, 95],
    second_blur_prob=0.8,
    resize_prob2=[0.3, 0.4, 0.3], resize_range2=[0.3, 1.2],
    noise_range2=[1, 25], poisson_scale_range2=[0.05, 2.5], jpeg_range2=[30, 95],
    gaussian_noise_prob=0.5, gray_noise_prob=0.4, gaussian_noise_prob2=0.5, gray_noise_prob2=0.4,
)
PASD_DEGRADATION = dict(
    SEESR_DEGRADATION,
    resize_range=[0.3, 1.5],
    noise_range=[1, 15], poisson_scale_range=[0.05, 2.0], jpeg_range=[60, 95],
    second_blur_prob=0.5,
    resize_range2=[0.6, 1.2],
    noise_range2=[1, 12], poisson_scale_range2=[0.05, 1.0], jpeg_range2=[60, 100],
)

# blur kernel parameters; blur_sigma is for the first degradation stage, blur_sigma2 for the second one,
# betag_range and betap_range are used in both
SEESR_KERNEL = dict(blur_sigma=[0.2, 3], blur_sigma2=[0.2, 1.5], betag_range=[0.5, 4], betap_range=[1, 2])
STABLESR_KERNEL = dict(blur_sigma=[0.2, 1.5], blur_sigma2=[0.2, 1.0], betag_range=[0.5, 2.0], betap_range=[1, 1.5])

PRESETS = {
    'tair': dict(degradation=SEESR_DEGRADATION, kernel=SEESR_KERNEL, use_hflip=False),
    'pasd': dict(degradation=PASD_DEGRADATION, kernel=SEESR_KERNEL, use_hflip=False),
    'stablesr': dict(degradation=PASD_DEGRADATION, kernel=STABLESR_KERNEL, use_hflip=True),
}

# the same for every preset
KERNEL_LIST = ['iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso']
KERNEL_PROB = [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]
SINC_PROB = 0.1
SINC_PROB2 = 0.1
FINAL_SINC_PROB = 0.8
KERNEL_SIZES = [2 * v + 1 for v in range(3, 11)]  # 7 to 21, padded to 21


def make_blur_kernel(blur_sigma, betag_range, betap_range, sinc_prob):
    kernel_size = random.choice(KERNEL_SIZES)
    if np.random.uniform() < sinc_prob:
        omega_c = np.random.uniform(np.pi / 3, np.pi) if kernel_size < 13 else np.random.uniform(np.pi / 5, np.pi)
        kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
    else:
        kernel = random_mixed_kernels(
            KERNEL_LIST, KERNEL_PROB, kernel_size, blur_sigma, blur_sigma, [-math.pi, math.pi],
            betag_range, betap_range, noise_range=None)
    pad = (21 - kernel_size) // 2
    return torch.FloatTensor(np.pad(kernel, ((pad, pad), (pad, pad))))


class GTDataset(torch.utils.data.Dataset):
    """GT image (RGB, [0, 1]) and the random blur kernels of the two degradation stages and the final sinc filter."""

    def __init__(self, paths, kernel, use_hflip):
        self.paths = paths
        self.kernel = kernel
        self.use_hflip = use_hflip
        self.pulse = torch.zeros(21, 21)  # convolving with it does nothing
        self.pulse[10, 10] = 1

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        k = self.kernel
        img = cv2.imread(str(self.paths[index])).astype(np.float32) / 255
        img = augment(img, self.use_hflip, False)
        gt = torch.from_numpy(np.ascontiguousarray(img[..., ::-1].transpose(2, 0, 1)))
        if np.random.uniform() < FINAL_SINC_PROB:
            omega_c = np.random.uniform(np.pi / 3, np.pi)
            sinc_kernel = torch.FloatTensor(circular_lowpass_kernel(omega_c, random.choice(KERNEL_SIZES), pad_to=21))
        else:
            sinc_kernel = self.pulse
        return {
            'gt': gt,
            'kernel1': make_blur_kernel(k['blur_sigma'], k['betag_range'], k['betap_range'], SINC_PROB),
            'kernel2': make_blur_kernel(k['blur_sigma2'], k['betag_range'], k['betap_range'], SINC_PROB2),
            'sinc_kernel': sinc_kernel,
            'name': self.paths[index].stem,
        }


def random_resize_scale(resize_prob, resize_range):
    direction = random.choices(['up', 'down', 'keep'], resize_prob)[0]
    if direction == 'up':
        return random.uniform(1, resize_range[1])
    if direction == 'down':
        return random.uniform(resize_range[0], 1)
    return 1


def add_noise(img, gaussian_prob, noise_range, poisson_scale_range, gray_prob):
    if random.random() < gaussian_prob:
        return random_add_gaussian_noise_pt(img, sigma_range=noise_range, clip=True, rounds=False, gray_prob=gray_prob)
    return random_add_poisson_noise_pt(img, scale_range=poisson_scale_range, gray_prob=gray_prob, clip=True, rounds=False)


def jpeg(img, jpeger, quality_range):
    quality = img.new_zeros(img.size(0)).uniform_(*quality_range)
    return jpeger(torch.clamp(img, 0, 1), quality=quality)


def degrade(batch, p, jpeger, usm_sharpener, device):
    """Real-ESRGAN second-order degradation of a batch of GT images. Returns the LR batch, GT / 4 in size."""
    gt = usm_sharpener(batch['gt'].to(device))
    kernel1, kernel2, sinc_kernel = (batch[k].to(device) for k in ('kernel1', 'kernel2', 'sinc_kernel'))
    h, w = gt.shape[2:]

    # first degradation: blur, resize, noise, JPEG
    out = filter2D(gt, kernel1)
    out = F.interpolate(out, scale_factor=random_resize_scale(p['resize_prob'], p['resize_range']),
                        mode=random.choice(['area', 'bilinear', 'bicubic']))
    out = add_noise(out, p['gaussian_noise_prob'], p['noise_range'], p['poisson_scale_range'], p['gray_noise_prob'])
    out = jpeg(out, jpeger, p['jpeg_range'])

    # second degradation: blur, resize, noise
    if random.random() < p['second_blur_prob']:
        out = filter2D(out, kernel2)
    scale = random_resize_scale(p['resize_prob2'], p['resize_range2'])
    out = F.interpolate(out, size=(int(h / SCALE * scale), int(w / SCALE * scale)),
                        mode=random.choice(['area', 'bilinear', 'bicubic']))
    out = add_noise(out, p['gaussian_noise_prob2'], p['noise_range2'], p['poisson_scale_range2'], p['gray_noise_prob2'])

    # JPEG and [resize back + sinc filter], in either order
    def resize_back_and_sinc(x):
        x = F.interpolate(x, size=(h // SCALE, w // SCALE), mode=random.choice(['area', 'bilinear', 'bicubic']))
        return filter2D(x, sinc_kernel)

    if random.random() < 0.5:
        out = jpeg(resize_back_and_sinc(out), jpeger, p['jpeg_range2'])
    else:
        out = resize_back_and_sinc(jpeg(out, jpeger, p['jpeg_range2']))
    return torch.clamp(out, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gt_path', required=True, help='folder with the GT images (jpg or png)')
    parser.add_argument('--output_folder', required=True, help='LR images are saved here as <img_id>.png')
    parser.add_argument('--preset', required=True, choices=PRESETS, help='degradation setting')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1024)
    parser.add_argument('--limit', type=int, default=0, help='only process the first N images (quick check)')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True  # the 51x51 convolution of the USM sharpener is 100x slower without it
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    preset = PRESETS[args.preset]

    paths = sorted(p for p in Path(args.gt_path).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if args.limit:
        paths = paths[:args.limit]
    os.makedirs(args.output_folder, exist_ok=True)
    loader = torch.utils.data.DataLoader(
        GTDataset(paths, preset['kernel'], preset['use_hflip']), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, drop_last=False)
    jpeger = DiffJPEG(differentiable=False).to(device)
    usm_sharpener = USMSharp().to(device)

    with torch.no_grad():
        for batch in tqdm(loader):
            lr = degrade(batch, preset['degradation'], jpeger, usm_sharpener, device)
            lr = (lr * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
            for name, img in zip(batch['name'], lr):
                cv2.imwrite(os.path.join(args.output_folder, f'{name}.png'), img[..., ::-1])


if __name__ == '__main__':
    main()
