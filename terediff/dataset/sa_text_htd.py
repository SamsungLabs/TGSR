from typing import Dict, Sequence, Mapping, Any, Optional, List
import math
import random
import time
import io

import numpy as np
import torch
from torch.utils import data
from PIL import Image

from .degradation import circular_lowpass_kernel, random_mixed_kernels
from ..utils.common import instantiate_from_config
from .utils import load_file_list, center_crop_arr, random_crop_arr, augment
import torchvision.transforms as T


# For val_lq (range [0, 1])
preprocess_lq = T.Compose([
    T.Resize(size=(512, 512), interpolation=T.InterpolationMode.BICUBIC)
])

class SATextHTDDataset(data.Dataset):
    """RealESRGANDataset variant that loads pre-computed SR and LR images instead of
    synthesizing the degradation."""

    def __init__(
        self,
        file_list: str,
        file_backend_cfg: Mapping[str, Any],
        out_size: int,
        crop_type: str,
        use_hflip: bool,
        use_rot: bool,
        p_empty_prompt: float,
        data_args=None,
        lr_list: Optional[str] = None,
        gen_kernels: bool = False,
        # blur kernel settings of the first degradation stage
        blur_kernel_size: int = 21,
        kernel_list: Sequence[str] = ('iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso'),
        kernel_prob: Sequence[float] = (0.45, 0.25, 0.12, 0.03, 0.12, 0.03),
        blur_sigma: Sequence[float] = (0.2, 3),
        betag_range: Sequence[float] = (0.5, 4),
        betap_range: Sequence[float] = (1, 2),
        sinc_prob: float = 0.1,
        # blur kernel settings of the second degradation stage
        blur_kernel_size2: int = 21,
        kernel_list2: Sequence[str] = ('iso', 'aniso', 'generalized_iso', 'generalized_aniso', 'plateau_iso', 'plateau_aniso'),
        kernel_prob2: Sequence[float] = (0.45, 0.25, 0.12, 0.03, 0.12, 0.03),
        blur_sigma2: Sequence[float] = (0.2, 1.5),
        betag_range2: Sequence[float] = (0.5, 4),
        betap_range2: Sequence[float] = (1, 2),
        sinc_prob2: float = 0.1,
        final_sinc_prob: float = 0.8,
    ) -> "SATextHTDDataset":
        super(SATextHTDDataset, self).__init__()

        self.gen_kernels = gen_kernels
        self.data_args = data_args
        
        self.file_list = file_list
        self.lr_list = lr_list
        self.image_files = load_file_list(file_list, lr_list_path=lr_list, data_args=data_args)
        
        self.file_backend = instantiate_from_config(file_backend_cfg)
        self.out_size = out_size
        self.crop_type = crop_type
        assert self.crop_type in ["none", "center", "random"]

        self.blur_kernel_size = blur_kernel_size
        self.kernel_list = kernel_list
        self.kernel_prob = kernel_prob
        self.blur_sigma = blur_sigma
        self.betag_range = betag_range
        self.betap_range = betap_range
        self.sinc_prob = sinc_prob

        self.blur_kernel_size2 = blur_kernel_size2
        self.kernel_list2 = kernel_list2
        self.kernel_prob2 = kernel_prob2
        self.blur_sigma2 = blur_sigma2
        self.betag_range2 = betag_range2
        self.betap_range2 = betap_range2
        self.sinc_prob2 = sinc_prob2

        # a final sinc filter
        self.final_sinc_prob = final_sinc_prob

        self.use_hflip = use_hflip
        self.use_rot = use_rot

        # kernel size ranges from 7 to 21
        self.kernel_range = [2 * v + 1 for v in range(3, 11)]
        # TODO: kernel range is now hard-coded, should be in the configure file
        # convolving with pulse tensor brings no blurry effect
        self.pulse_tensor = torch.zeros(21, 21).float()
        self.pulse_tensor[10, 10] = 1

        self.p_empty_prompt = p_empty_prompt
        
    def load_gt_image(
        self, image_path: str, max_retry: int = 5
    ) -> Optional[np.ndarray]:
        image_bytes = None
        while image_bytes is None:
            if max_retry == 0:
                return None
            try:
                image_bytes = self.file_backend.get(image_path)
            except:
                # file does not exist
                return None
            max_retry -= 1
            if image_bytes is None:
                time.sleep(0.5)

        try:
            # failed to decode image bytes
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except:
            return None

        if self.crop_type != "none":
            if image.height == self.out_size and image.width == self.out_size:
                image = np.array(image)
            else:
                if self.crop_type == "center":
                    image = center_crop_arr(image, self.out_size)
                elif self.crop_type == "random":
                    image = random_crop_arr(image, self.out_size, min_crop_frac=0.7)
        else:
            #print(image.height, image.width, self.out_size)
            #assert image.height == self.out_size and image.width == self.out_size
            image = np.array(image)
        # hwc, rgb, 0,255, uint8
        return image

    @torch.no_grad()
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        # -------------------------------- Load hq images -------------------------------- #
        # load gt image
        img_gt = None
        while img_gt is None:
            # load meta file
            image_file = self.image_files[index]
            lr_file = self.image_files[index].get('lr_path', None)
            gt_path = image_file["image_path"]
            prompt = image_file["prompt"]
            text = image_file["text"]
            bbox = image_file["bbox"]
            bbox_labels = image_file["bbox_labels"]
            text_enc = image_file["text_enc"]
            img_name = image_file['img_name']
            poly = image_file.get('poly')
            confidence_mask = image_file["confidence_mask"]
            
            img_gt = self.load_gt_image(gt_path)
            img_lr = self.load_gt_image(lr_file) if lr_file is not None else None
            if img_lr is not None:
                img_lr = preprocess_lq(Image.fromarray(img_lr))
                img_lr = np.array(img_lr)
            if img_gt is None:
                print(f"failed to load {gt_path}, try another image")
                index = random.randint(0, len(self) - 1)

        # hwc, rgb to bgr, [0, 255] to [0, 1], float32
        img_hq = (img_gt[..., ::-1] / 255.0).astype(np.float32)
        if img_lr is not None:
            img_lr = (img_lr[..., ::-1] / 255.0).astype(np.float32)
        if np.random.uniform() < self.p_empty_prompt:
            prompt = ""

        # -------------------- Do augmentation for training: flip, rotation -------------------- #
        if lr_file is None:
            img_hq = augment(img_hq, self.use_hflip, self.use_rot)

        if not self.gen_kernels:
            # pulse placeholders with the shapes collate_fn_real expects
            kernel = np.zeros((21, 21), dtype=np.float32); kernel[10, 10] = 1.0
            kernel2 = np.zeros((21, 21), dtype=np.float32); kernel2[10, 10] = 1.0
            sinc_kernel = self.pulse_tensor
        else:
            # ------------------------ Generate kernels (used in the first degradation) ------------------------ #
            kernel_size = random.choice(self.kernel_range)
            if np.random.uniform() < self.sinc_prob:
                # this sinc filter setting is for kernels ranging from [7, 21]
                if kernel_size < 13:
                    omega_c = np.random.uniform(np.pi / 3, np.pi)
                else:
                    omega_c = np.random.uniform(np.pi / 5, np.pi)
                kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
            else:
                kernel = random_mixed_kernels(
                    self.kernel_list,
                    self.kernel_prob,
                    kernel_size,
                    self.blur_sigma,
                    self.blur_sigma,
                    [-math.pi, math.pi],
                    self.betag_range,
                    self.betap_range,
                    noise_range=None,
                )
            # pad kernel
            pad_size = (21 - kernel_size) // 2
            kernel = np.pad(kernel, ((pad_size, pad_size), (pad_size, pad_size)))

            # ------------------------ Generate kernels (used in the second degradation) ------------------------ #
            kernel_size = random.choice(self.kernel_range)
            if np.random.uniform() < self.sinc_prob2:
                if kernel_size < 13:
                    omega_c = np.random.uniform(np.pi / 3, np.pi)
                else:
                    omega_c = np.random.uniform(np.pi / 5, np.pi)
                kernel2 = circular_lowpass_kernel(omega_c, kernel_size, pad_to=False)
            else:
                kernel2 = random_mixed_kernels(
                    self.kernel_list2,
                    self.kernel_prob2,
                    kernel_size,
                    self.blur_sigma2,
                    self.blur_sigma2,
                    [-math.pi, math.pi],
                    self.betag_range2,
                    self.betap_range2,
                    noise_range=None,
                )

            # pad kernel
            pad_size = (21 - kernel_size) // 2
            kernel2 = np.pad(kernel2, ((pad_size, pad_size), (pad_size, pad_size)))

            # ------------------------------------- the final sinc kernel ------------------------------------- #
            if np.random.uniform() < self.final_sinc_prob:
                kernel_size = random.choice(self.kernel_range)
                omega_c = np.random.uniform(np.pi / 3, np.pi)
                sinc_kernel = circular_lowpass_kernel(omega_c, kernel_size, pad_to=21)
                sinc_kernel = torch.FloatTensor(sinc_kernel)
            else:
                sinc_kernel = self.pulse_tensor

        # [0, 1], BGR to RGB, HWC to CHW
        img_hq = torch.from_numpy(img_hq[..., ::-1].transpose(2, 0, 1).copy()).float()
        if img_lr is not None:
            img_lr = torch.from_numpy(img_lr[..., ::-1].transpose(2, 0, 1).copy()).float()
        kernel = torch.FloatTensor(kernel)
        kernel2 = torch.FloatTensor(kernel2)
        
        return img_hq, kernel, kernel2, sinc_kernel, prompt, text, bbox, poly, text_enc, img_name, confidence_mask, bbox_labels, img_lr

    def __len__(self) -> int:
        return len(self.image_files)



def collate_fn_real(batch):

    gt, kernel, kernel2, sinc_kernel, prompt, text, bbox, poly, text_enc, img_name, confidence_mask, bbox_labels, img_lr  = zip(*batch)

    # Convert lists of tensors to stacked tensors safely
    gt = torch.stack([x.clone().detach() for x in gt])
    lr = torch.stack([x.clone().detach() for x in img_lr])
    # lq = torch.stack([x.clone().detach() for x in lq])
    kernel = torch.stack([x.clone().detach() for x in kernel])
    kernel2 = torch.stack([x.clone().detach() for x in kernel2])
    sinc_kernel = torch.stack([x.clone().detach() for x in sinc_kernel])
    confidence_mask = torch.stack([x.clone().detach() for x in confidence_mask])

    
    text_enc_tensor=[]
    # preprocess text_enc
    for i in range(len(text_enc)):
        text_enc_tensor.append(torch.tensor(text_enc[i], dtype=torch.int32))


    poly_tensor=[]
    # process poly
    for i in range(len(poly)):
        poly_tensor.append(torch.tensor(np.array(poly[i]), dtype=torch.float32))
    
    return {
            "hq": gt,                           # b 3 512 512 
            "kernel1": kernel,                  # len(kernel)=b, kernel[0].shape: 21 21
            "kernel2": kernel2,
            "sinc_kernel": sinc_kernel,
            "prompt": list(prompt),
            'text': list(text),
            'bbox': list(bbox),
            'poly': list(poly_tensor),
            'text_enc': list(text_enc_tensor),
            'img_name': list(img_name),
            'confidence_mask': confidence_mask,
            'bbox_labels': list(bbox_labels),
            'lr': lr,                           # b 3 512 512
        }
