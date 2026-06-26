#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run inference for CFRN and dump prediction maps (grayscale PNGs).
Supports:
  - FP32 checkpoint (state_dict)
  - Quant checkpoint saved by tools/quantize_cfrn.py (contains quant_config + quantized state_dict)
"""
from __future__ import annotations

import os
import sys
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMEWORK_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, FRAMEWORK_DIR)

from model_sources.cfrn.lib.CFRNet import Network
from model_sources.cfrn.utils.data_val import test_dataset
from quantlib.builder import load_state_dict_flexible, rebuild_quant_model_from_checkpoint

import torch.nn.functional as F

# --- 专家补丁：强制对齐 grid_sample 的精度 ---
orig_grid_sample = F.grid_sample
def patched_grid_sample(input, grid, *args, **kwargs):
    # 强制让 grid 的精度与 input 保持一致
    return orig_grid_sample(input, grid.to(input.dtype), *args, **kwargs)
F.grid_sample = patched_grid_sample
# -------------------------------------------

def parse_args():
    p = argparse.ArgumentParser("Infer CFRN (FP32 or Quant)")
    p.add_argument("--trainsize", type=int, default=384)
    p.add_argument("--cfg", type=str, default="configs/cfrn/main/swin_base_patch4_window12_384.yaml")
    p.add_argument("--opts", default=None, nargs="+")
    p.add_argument("--zip", action="store_true")
    p.add_argument("--cache-mode", type=str, default="part", choices=["no", "full", "part"])
    p.add_argument("--resume", default=None)
    p.add_argument("--accumulation-steps", type=int, default=None)
    p.add_argument("--use-checkpoint", action="store_true")
    p.add_argument("--amp-opt-level", type=str, default="O1", choices=["O0", "O1", "O2"])
    p.add_argument("--tag", default=None)
    p.add_argument("--eval", action="store_true")
    p.add_argument("--throughput", action="store_true")

    p.add_argument("--dataset_root", type=str, default="assets/datasets/cod/TestDataset/CHAMELEON/")
    p.add_argument("--ckpt", type=str, default=None, help="FP32 state_dict ckpt (Net_epoch_best.pth)")
    p.add_argument("--quant_ckpt", type=str, default=None, help="Quant checkpoint from quantize_cfrn.py")
    p.add_argument("--save_dir", type=str, default=None, help="where to save predicted PNGs")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--triton",
        action="store_true",
        help="Enable CFRN real-quantized Triton kernels for supported QuantLinear and 1x1 QuantConv2d modules.",
    )
    p.add_argument(
        "--triton-out-dtype",
        type=str,
        default="fp16",
        choices=["fp16", "fp32"],
        help="Output dtype used by the Triton quantized GEMM kernels.",
    )
    return p.parse_args()


def build_fp_model(opt, device: torch.device):
    opt.no_swin_pretrain = True
    # make Network skip swin pretrain
    opt.load = "skip"
    model = Network(opt).to(device)
    return model


@torch.no_grad()
def main():
    opt = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(opt.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    assert (opt.ckpt is not None) ^ (opt.quant_ckpt is not None), "Provide exactly one of --ckpt or --quant_ckpt"

    model = build_fp_model(opt, device)

    if opt.quant_ckpt is not None:
        model = rebuild_quant_model_from_checkpoint(model, opt.quant_ckpt, device)
        if opt.triton:
            if device.type != "cuda":
                raise RuntimeError("--triton requires CUDA. Use GPU inference or omit --triton.")
            from quantlib.triton_qmodules import (  # noqa: WPS433
                TRITON_AVAILABLE,
                convert_to_triton_accel,
                prepare_real_quant_buffers_for_inference,
            )

            if not TRITON_AVAILABLE:
                raise RuntimeError("Triton is not available. Install it with `python -m pip install triton`.")
            out_dtype = torch.float16 if opt.triton_out_dtype == "fp16" else torch.float32
            convert_to_triton_accel(model, out_dtype=out_dtype, verbose=True)
            print("[TritonAccel] buffer_prepare:", prepare_real_quant_buffers_for_inference(model))
        tag = os.path.splitext(os.path.basename(opt.quant_ckpt))[0]
    else:
        if opt.triton:
            raise ValueError("--triton requires --quant_ckpt; FP32 checkpoints do not use quantized Triton kernels.")
        missing, unexpected = load_state_dict_flexible(model, opt.ckpt, device)
        print(f"[Load FP32] missing={len(missing)} unexpected={len(unexpected)}")
        tag = os.path.splitext(os.path.basename(opt.ckpt))[0]

    model.eval()

    img_root = os.path.join(opt.dataset_root, "Imgs/")
    gt_root = os.path.join(opt.dataset_root, "GT/")
    loader = test_dataset(img_root, gt_root, opt.trainsize)

    if opt.save_dir is None:
        opt.save_dir = os.path.join("./res_quant/", tag, "CHAMELEON")
    os.makedirs(opt.save_dir, exist_ok=True)

    for i in range(loader.size):
        image, gt, name, _ = loader.load_data()
        gt = np.asarray(gt, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image.to(device, non_blocking=True)

        # infer_cfrn.py (在 model(image) 之前)
        param = next(model.parameters())
        image = image.to(device=param.device, dtype=param.dtype)
        resf, _ = model(image)
        res = F.interpolate(resf, size=gt.shape, mode="bilinear", align_corners=False)
        res = res.sigmoid().detach().cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)

        out_path = os.path.join(opt.save_dir, name)
        cv2.imwrite(out_path, (res * 255).astype(np.uint8))
        if (i + 1) % 50 == 0 or (i + 1) == loader.size:
            print(f"[Infer] {i+1}/{loader.size} -> {out_path}")

    print(f"[Done] Saved predictions to: {opt.save_dir}")


if __name__ == "__main__":
    main()
