from __future__ import annotations

"""
Quantize CFRN (CFRNet) with a trimmed quant stack.

Kept (core):
    - DSTG: per_dstg_group activation quant (group_size default 32)
    - DCRP: joint constraints (tau + zero_ratio)
  - EP (optional): outlier bypass residual (+ optional topk)

Removed:
  - CSS / dual-clip / token bypass ratio
  - centering / RMS cap
  - Hadamard rotation / channel permutation / SmoothQuant
  - per-layer JSON injection
  - IO correction
"""

import os
import sys
import argparse
from typing import List, Optional, Tuple, Dict, Any

import torch
import torch.nn as nn

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMEWORK_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, FRAMEWORK_DIR)

from quantlib.config import QuantConfig
from quantlib.qmodules import QuantLinear, QuantConv2d, QuantConv1d
from model_sources.cfrn.utils.data_val import test_dataset
from quantlib.calib import CalibrationContext

from model_sources.cfrn.lib.CFRNet import Network


def _csv_list(s: Optional[str]) -> Optional[List[str]]:
    if s is None or str(s).strip() == "":
        return None
    return [x.strip() for x in str(s).split(",") if x.strip()]


def _infer_bits(quant_mode: str) -> Tuple[int, int]:
    quant_mode = str(quant_mode).lower()
    if quant_mode == "w4a4":
        return 4, 4
    if quant_mode == "w4a8":
        return 4, 8
    if quant_mode == "w8a8":
        return 8, 8
    raise ValueError(f"Unsupported quant_mode: {quant_mode}")


def _none_if_negative(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    v = float(v)
    return None if v < 0 else v


def parse_args():
    p = argparse.ArgumentParser("Quantize CFRN (CFRNet) - DSTG + DCRP")

    # Model/runtime args (keep for CFRNet/Swin option compatibility)
    p.add_argument("--ckpt", type=str, default="assets/model_weights/cfrn/Net_epoch_best.pth")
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
    p.add_argument("--dataset_root", type=str, default="assets/datasets/cod/TrainValDataset")
    p.add_argument("--calib_seed", type=int, default=3407)
    p.add_argument("--calib_num", type=int, default=128)

    # Output
    p.add_argument("--out", type=str, default="artifacts/checkpoints/exports/cfrn_quant/")
    p.add_argument("--name", type=str, default=None)

    # Quant core
    p.add_argument("--quant_mode", type=str, default="w4a4", choices=["w4a4", "w4a8", "w8a8"])
    p.add_argument(
        "--recipe",
        type=str,
        default="custom",
        choices=["custom", "legacy_our", "dstg_dcrp"],
        help=(
            "Preset quantization recipe. legacy_our uses the released COD-TDQ "
            "W4A4 settings; dstg_dcrp enables the paper DCRP defaults."
        ),
    )

    # Weight quant
    p.add_argument("--w_group_size", type=int, default=None, help="Optional group-wise weight quant")
    p.add_argument("--w_clip", type=float, default=None, help="Optional weight abs clip percentile (approx)")

    # Activation quant
    p.add_argument(
        "--act_mode",
        type=str,
        default="per_token_group",
        choices=["per_tensor", "per_channel", "per_dstg_group", "per_token_group"],
    )
    p.add_argument("--dstg_group_size", "--act_group_size", dest="dstg_group_size", type=int, default=32, help="DSTG group_size (recommended 32)")

    # DSTG clip
    p.add_argument("--dstg_clip_percentile", "--token_clip_percentile", dest="dstg_clip_percentile", type=float, default=None, help="kthvalue percentile on |x| within each group")

    # DCRP (joint)
    p.add_argument(
        "--dcrp_tau",
        "--token_step_over_std",
        dest="dcrp_tau",
        type=float,
        default=None,
        help="DCRP tau. Omit or pass a negative value to disable.",
    )
    p.add_argument(
        "--dcrp_zero_ratio",
        "--token_zero_ratio",
        dest="dcrp_zero_ratio",
        type=float,
        default=None,
        help="DCRP zero_ratio. Omit or pass a negative value to disable.",
    )

    # EP (optional)
    p.add_argument("--token_outlier_bypass", action="store_true", help="Enable EP residual bypass for clipped tail")
    p.add_argument("--token_outlier_topk", type=int, default=0, help="EP residual topk (0=keep all; 4=engineer-friendly)")

    # patterns
    p.add_argument("--skip_patterns", type=str, default=None, help='Comma-separated substr patterns to skip quant')

    # compute dtype
    p.add_argument("--compute_dtype", type=str, default="fp16", choices=["fp16", "fp32"])

    return p.parse_args()


# -----------------------------------------------------------------------------
# Checkpoint utils (standalone)
# -----------------------------------------------------------------------------
def _extract_state_dict(obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for k in ("state_dict", "model", "net", "params"):
            if k in obj and isinstance(obj[k], dict):
                return obj[k]
        if all(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    raise ValueError("Unsupported checkpoint format (cannot find state_dict)")


def load_state_dict_flexible(model: nn.Module, ckpt_path: str, device: torch.device) -> Tuple[List[str], List[str]]:
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = _extract_state_dict(ckpt)

    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k[len("module."):]: v for k, v in sd.items()}

    missing, unexpected = model.load_state_dict(sd, strict=False)
    return list(missing), list(unexpected)


def save_quant_checkpoint(
    path: str,
    q_model: nn.Module,
    qcfg: QuantConfig,
    extra: Optional[Dict[str, Any]] = None,
    quant_config_override: Optional[Dict[str, Any]] = None,
) -> None:
    cpu_sd = {}
    for k, v in q_model.state_dict().items():
        if torch.is_tensor(v):
            cpu_sd[k] = v.detach().cpu()
        else:
            cpu_sd[k] = v
    payload = {
        "state_dict": cpu_sd,
        "quant_config": quant_config_override
        if quant_config_override is not None
        else (qcfg.to_dict() if hasattr(qcfg, "to_dict") else {}),
        "extra": extra or {},
    }
    torch.save(payload, path)


# -----------------------------------------------------------------------------
# Replacement / quantization
# -----------------------------------------------------------------------------
def match_any(name: str, patterns: Optional[List[str]]) -> bool:
    if not patterns:
        return False
    for p in patterns:
        if p and (p in name):
            return True
    return False


@torch.no_grad()
def quantize_model_inplace(model: nn.Module, qcfg: QuantConfig) -> Dict[str, int]:
    stats = {"linear": 0, "conv2d": 0, "conv1d": 0, "skipped": 0}
    skip = qcfg.skip_patterns or []

    def _recurse(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name

            if match_any(full_name, skip):
                stats["skipped"] += 1
                continue

            if isinstance(child, nn.Linear) and bool(getattr(qcfg, "quant_linear", True)):
                qmod = QuantLinear(
                    child,
                    w_bits=int(qcfg.w_bits),
                    a_bits=int(qcfg.a_bits),
                    w_per_channel=bool(qcfg.w_per_channel),
                    w_group_size=qcfg.w_group_size,
                    w_clip_percentile=qcfg.w_clip_percentile,
                    act_mode=str(qcfg.act_mode),
                    act_group_size=int(qcfg.act_group_size),
                    dstg_group_size=int(qcfg.dstg_group_size),
                    act_per_channel=bool(qcfg.a_per_channel),
                    a_clip_percentile=qcfg.a_clip_percentile,
                    dstg_clip_percentile=qcfg.dstg_clip_percentile,
                    token_clip_percentile=qcfg.token_clip_percentile,
                    token_outlier_bypass=bool(qcfg.token_outlier_bypass),
                    token_outlier_topk=int(qcfg.token_outlier_topk),
                    dcrp_tau=qcfg.dcrp_tau,
                    dcrp_zero_ratio=qcfg.dcrp_zero_ratio,
                    token_step_over_std=qcfg.token_step_over_std,
                    token_zero_ratio=qcfg.token_zero_ratio,
                    compute_dtype=str(qcfg.compute_dtype),
                    full_name=full_name,
                )
                setattr(parent, child_name, qmod)
                stats["linear"] += 1
                continue

            if isinstance(child, nn.Conv2d) and bool(getattr(qcfg, "quant_conv", True)):
                qmod = QuantConv2d(
                    child,
                    w_bits=int(qcfg.w_bits),
                    a_bits=int(qcfg.a_bits),
                    w_per_channel=bool(qcfg.w_per_channel),
                    w_clip_percentile=qcfg.w_clip_percentile,
                    act_per_channel=bool(qcfg.a_per_channel),
                    a_clip_percentile=qcfg.a_clip_percentile,
                    compute_dtype=str(qcfg.compute_dtype),
                    full_name=full_name,
                )
                setattr(parent, child_name, qmod)
                stats["conv2d"] += 1
                continue

            if isinstance(child, nn.Conv1d) and bool(getattr(qcfg, "quant_conv", True)):
                qmod = QuantConv1d(
                    child,
                    w_bits=int(qcfg.w_bits),
                    a_bits=int(qcfg.a_bits),
                    w_per_channel=bool(qcfg.w_per_channel),
                    w_clip_percentile=qcfg.w_clip_percentile,
                    act_per_channel=bool(qcfg.a_per_channel),
                    a_clip_percentile=qcfg.a_clip_percentile,
                    compute_dtype=str(qcfg.compute_dtype),
                    full_name=full_name,
                )
                setattr(parent, child_name, qmod)
                stats["conv1d"] += 1
                continue

            _recurse(child, full_name)

    _recurse(model, "")
    return stats


def _default_out_name(qcfg: QuantConfig) -> str:
    return (
        f"CFRN_DSTGDCRP_"
        f"w{qcfg.w_bits}a{qcfg.a_bits}_"
        f"act{qcfg.act_mode}_gs{qcfg.dstg_group_size}_"
        f"dcp{qcfg.dstg_clip_percentile}_"
        f"tau{qcfg.dcrp_tau}_zr{qcfg.dcrp_zero_ratio}_"
        f"ep{int(qcfg.token_outlier_bypass)}_topk{qcfg.token_outlier_topk}.pth"
    )


def _apply_recipe(opt) -> None:
    recipe = str(getattr(opt, "recipe", "custom")).lower()
    if recipe == "legacy_our":
        opt.quant_mode = "w4a4"
        opt.act_mode = "per_token_group"
        opt.dstg_group_size = 32
        opt.dstg_clip_percentile = None
        opt.dcrp_tau = None
        opt.dcrp_zero_ratio = None
        opt.token_outlier_bypass = False
        opt.token_outlier_topk = 0
        opt.compute_dtype = "fp16"
    elif recipe == "dstg_dcrp":
        opt.act_mode = "per_dstg_group"
        opt.dstg_group_size = 32 if opt.dstg_group_size is None else int(opt.dstg_group_size)
        if opt.dcrp_tau is None:
            opt.dcrp_tau = 1.0
        if opt.dcrp_zero_ratio is None:
            opt.dcrp_zero_ratio = 0.2

    opt.dcrp_tau = _none_if_negative(opt.dcrp_tau)
    opt.dcrp_zero_ratio = _none_if_negative(opt.dcrp_zero_ratio)


def _method_name(opt, w_bits: int, a_bits: int) -> str:
    recipe = str(getattr(opt, "recipe", "custom")).lower()
    if recipe == "legacy_our":
        return "w4a4_act_per_group32"
    if recipe == "dstg_dcrp" or (opt.dcrp_tau is not None and opt.dcrp_zero_ratio is not None):
        return "dstg_dcrp"
    return f"w{w_bits}a{a_bits}_act_per_group{int(opt.dstg_group_size)}"


def _legacy_cfrn_quant_config_dict(qcfg: QuantConfig) -> Dict[str, Any]:
    d = qcfg.to_dict()
    d["method"] = "w4a4_act_per_group32"
    d["act_mode"] = "per_token_group"
    d["act_group_size"] = 32
    d["token_clip_percentile"] = None
    d["token_step_over_std"] = None
    d["token_zero_ratio"] = None
    d["token_outlier_bypass"] = False
    d["token_outlier_topk"] = 0
    d.pop("dstg_group_size", None)
    d.pop("dstg_clip_percentile", None)
    d.pop("dcrp_tau", None)
    d.pop("dcrp_zero_ratio", None)
    d.pop("qkv_k_dcrp_tau", None)
    d.pop("qkv_k_dcrp_zero_ratio", None)
    return d


def build_model(opt, device: torch.device) -> nn.Module:
    opt.no_swin_pretrain = True
    opt.load = opt.ckpt
    model = Network(opt).to(device)
    missing, unexpected = load_state_dict_flexible(model, opt.ckpt, device=device)
    print(f"[Load] missing={len(missing)} unexpected={len(unexpected)}")
    return model

@torch.no_grad()
def run_calibration(
    model: torch.nn.Module,
    opt,
    qcfg: QuantConfig,
    device: torch.device,
) -> CalibrationContext:
    img_root = os.path.join(opt.dataset_root, "Imgs/")
    gt_root = os.path.join(opt.dataset_root, "GT/")
    loader = test_dataset(img_root, gt_root, opt.trainsize)

    need_per_channel_stats = bool(qcfg.a_per_channel)

    calib = CalibrationContext(
        model=model,
        act_per_channel=need_per_channel_stats,
        act_sample_size=int(qcfg.calib_num),
        collect_linear_io=False,
        linear_io_max_rows=256,
    )

    model.eval()
    torch.manual_seed(int(opt.calib_seed))

    n = min(int(opt.calib_num), int(loader.size))
    print(f"[Calib] start: {n} images from {opt.dataset_root}")
    for i in range(n):
        image, gt, name, _ = loader.load_data()
        image = image.to(device, non_blocking=True)
        _ = model(image)
        if (i + 1) % 10 == 0 or (i + 1) == n:
            print(f"[Calib] {i+1}/{n}")

    calib.close()
    return calib

def main():
    opt = parse_args()
    _apply_recipe(opt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "This script expects CUDA."

    w_bits, a_bits = _infer_bits(opt.quant_mode)
    dcrp_tau = _none_if_negative(opt.dcrp_tau)
    dcrp_zero_ratio = _none_if_negative(opt.dcrp_zero_ratio)

    qcfg = QuantConfig(
        w_bits=w_bits,
        a_bits=a_bits,
        w_per_channel=True,
        w_group_size=opt.w_group_size,
        w_clip_percentile=opt.w_clip,
        a_per_channel=(str(opt.act_mode).lower() == "per_channel"),
        a_clip_percentile=None,
        method=_method_name(opt, w_bits, a_bits),
        act_mode=str(opt.act_mode),
        act_group_size=int(opt.dstg_group_size),
        dstg_group_size=int(opt.dstg_group_size),
        dstg_clip_percentile=opt.dstg_clip_percentile,
        token_clip_percentile=opt.dstg_clip_percentile,
        token_outlier_bypass=bool(opt.token_outlier_bypass),
        token_outlier_topk=int(opt.token_outlier_topk),
        dcrp_tau=dcrp_tau,
        dcrp_zero_ratio=dcrp_zero_ratio,
        token_step_over_std=dcrp_tau,
        token_zero_ratio=dcrp_zero_ratio,
        quant_conv=True,
        quant_linear=True,
        skip_patterns=_csv_list(opt.skip_patterns),
        compute_dtype=str(opt.compute_dtype),
        calib_num=int(opt.calib_num),
        calib_seed=int(opt.calib_seed),
    )
    qcfg.normalize_dstg_dcrp()

    # DCRP joint check: if one is None, disable both (avoid split activation).
    if (qcfg.dcrp_tau is None) != (qcfg.dcrp_zero_ratio is None):
        print("[Warn] DCRP requires BOTH tau and zero_ratio. Disable DCRP since one is missing.")
        qcfg.dcrp_tau = None
        qcfg.dcrp_zero_ratio = None
        qcfg.token_step_over_std = None
        qcfg.token_zero_ratio = None

    model = build_model(opt, device=device)
    calib = run_calibration(model, opt, qcfg, device=device)
    model.eval()

    stats = quantize_model_inplace(model, qcfg)
    print(f"[Quantize] replaced: Linear={stats['linear']} Conv2d={stats['conv2d']} Conv1d={stats['conv1d']} skipped={stats['skipped']}")

    os.makedirs(opt.out, exist_ok=True)
    if opt.name is None or str(opt.name).strip() == "":
        opt.name = _default_out_name(qcfg)

    out_path = os.path.join(opt.out, opt.name)
    qcfg_for_save = None
    if str(getattr(opt, "recipe", "custom")).lower() == "legacy_our":
        qcfg_for_save = _legacy_cfrn_quant_config_dict(qcfg)
    save_quant_checkpoint(out_path, model, qcfg, extra={"replace_stats": stats}, quant_config_override=qcfg_for_save)
    print(f"[Done] Saved quant checkpoint to: {out_path}")


if __name__ == "__main__":
    main()
