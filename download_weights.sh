#!/bin/bash
# DiffBIR weights used by the TeReDiff backbone (Stable Diffusion 2.1, SwinIR pre-cleaner, ControlNet).
# terediff.pt is downloaded separately, see README.md.
set -e
mkdir -p weights
cd weights
wget -c https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/realesrgan_s4_swinir_100k.pth
wget -c https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/DiffBIR_v2.1.pt
wget -c https://huggingface.co/lxq007/DiffBIR-v2/resolve/main/sd2.1-base-zsnr-laionaes5.ckpt
