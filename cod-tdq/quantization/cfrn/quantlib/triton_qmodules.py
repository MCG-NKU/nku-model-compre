# -*- coding: utf-8 -*-
"""
Triton-accelerated Quant modules for CFRN.

Workflow:
1) Load quant_ckpt with your existing `rebuild_quant_model_from_checkpoint`.
2) Call `convert_to_triton_accel(model)` to replace QuantLinear / QuantConv2d with Triton variants.

Acceleration strategy:
- QuantLinear: Triton int8 GEMM for per-tensor activation quant; supports group-wise scales.
- QuantConv2d: 1x1 conv -> GEMM + Triton; other conv -> cached fp16 weight (avoid per-forward dequant).
- QuantConv1d: cached fp16 weight.

Robustness:
- If Triton missing or activation is per-channel -> fallback (still caches weights).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_kernels import (
    TRITON_AVAILABLE,
    QGemmMeta,
    qgemm_nogroup,
    qgemm_group,
    qgemm_nogroup_from_fp,
    qgemm_group_from_fp,
    qgemm_act_group_from_fp,
    qgemm_act_group32_from_fp,
    qgemm_nogroup_w4packed_from_fp,
    qgemm_act_group_w4packed_from_fp,
)

from .quant_utils import calc_qparams_symmetric
from .quant_utils import unpack_int4
try:
    from .qmodules import QuantLinear, QuantConv2d, QuantConv1d, hadamard_blockwise
except Exception:
    from .qmodules import QuantLinear, QuantConv2d, QuantConv1d

    def hadamard_blockwise(x: torch.Tensor, block: int) -> torch.Tensor:
        # Compatibility fallback: some qmodules versions do not expose this helper.
        # Rotation is effectively disabled in this fallback path.
        return x


def _get_compute_dtype(name: str) -> torch.dtype:
    name = str(name).lower()
    if name in ("fp16", "float16", "half"):
        return torch.float16
    return torch.float32


def current_cuda_target() -> Dict[str, Any]:
    """Return the active CUDA target used for kernel launch selection."""
    if not torch.cuda.is_available():
        return {"device": "cpu", "name": "cpu", "capability": "cpu"}
    device_idx = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device_idx)
    return {
        "device": f"cuda:{device_idx}",
        "name": torch.cuda.get_device_name(device_idx),
        "capability": f"sm{major}{minor}",
    }


def make_qgemm_meta_for_current_gpu(*, out_dtype: torch.dtype, grouped: bool = False) -> QGemmMeta:
    """Select conservative Triton launch metadata for the active GPU.

    The benchmark target in this repo is RTX 4090 / Ada (SM89). The grouped path
    uses smaller tiles because group-wise scale application runs a K-group loop
    inside the kernel.
    """
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    else:
        major, minor = 0, 0

    if major >= 8:
        if grouped:
            return QGemmMeta(
                out_dtype=out_dtype,
                block_m=64,
                block_n=256,
                block_k=32,
                num_warps=4,
                num_stages=3,
            )
        return QGemmMeta(
            out_dtype=out_dtype,
            block_m=64,
            block_n=64,
            block_k=32,
            num_warps=4,
            num_stages=3,
        )

    if grouped:
        return QGemmMeta(
            out_dtype=out_dtype,
            block_m=64,
            block_n=64,
            block_k=32,
            num_warps=4,
            num_stages=2,
        )
    return QGemmMeta(out_dtype=out_dtype)


def _qmin_qmax(bits: int) -> Tuple[int, int]:
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    return qmin, qmax


@torch.no_grad()
def quantize_activation_int8(
    x: torch.Tensor,
    bits: int,
    scale: Optional[torch.Tensor],
    per_channel: bool,
    ch_axis: int,
    clip_percentile: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize activation into int8 container (even for int4, store values in int8).
    Returns (x_q_int8, used_scale).

    - scale provided: use static calibration scale
    - scale None: use dynamic calc_qparams_symmetric (keeps your percentile behavior)
    """
    assert x.is_cuda
    bits = int(bits)
    if bits >= 16:
        raise ValueError("bits < 16 required")

    qmin, qmax = _qmin_qmax(bits)

    if scale is None:
        # Fast path: for the common Triton case (per-tensor + no percentile clip),
        # avoid generic qparams helper and use absmax directly.
        if (not per_channel) and (clip_percentile is None):
            used_scale = (x.detach().float().abs().max() / float(qmax)).clamp(min=1e-8)
        else:
            qparams = calc_qparams_symmetric(
                x, bits=bits, per_channel=per_channel, ch_axis=ch_axis, clip_percentile=clip_percentile
            )
            used_scale = qparams.scale
    else:
        used_scale = scale

    used_scale = used_scale.to(device=x.device, dtype=torch.float32)
    x_fp32 = x.to(torch.float32)
    q = torch.round(x_fp32 / used_scale).clamp(qmin, qmax).to(torch.int8)
    return q, used_scale


@torch.no_grad()
def activation_scale_scalar(
    x: torch.Tensor,
    *,
    bits: int,
    scale: Optional[torch.Tensor],
    clip_percentile: Optional[float] = None,
) -> torch.Tensor:
    """Return a scalar activation scale without materializing quantized A."""
    bits = int(bits)
    if bits >= 16:
        raise ValueError("bits < 16 required")

    _, qmax = _qmin_qmax(bits)
    if scale is not None:
        if scale.numel() != 1:
            raise ValueError("Only scalar activation scale is supported by fused qgemm")
        return scale.to(device=x.device, dtype=torch.float32)

    if clip_percentile is None:
        return (x.detach().float().abs().max() / float(qmax)).clamp(min=1e-8)

    qparams = calc_qparams_symmetric(
        x, bits=bits, per_channel=False, ch_axis=-1, clip_percentile=clip_percentile
    )
    return qparams.scale.to(device=x.device, dtype=torch.float32)


@dataclass
class TritonAccelStats:
    linear_triton: int = 0
    linear_fallback: int = 0
    conv1x1_triton: int = 0
    conv_cached: int = 0
    conv1d_cached: int = 0
    cuda_target: Dict[str, Any] = None
    gemm_meta: Dict[str, Any] = None


class TritonQuantLinear(nn.Module):
    """Inference-only replacement for QuantLinear."""
    def __init__(self, *, out_dtype: torch.dtype = torch.float16):
        super().__init__()
        self.out_dtype = out_dtype

        self.in_features: int = 0
        self.out_features: int = 0
        self.w_bits: int = 0
        self.a_bits: int = 0
        self.act_per_channel: bool = False
        self.w_group_size: Optional[int] = None
        self.a_clip_percentile: Optional[float] = None
        self.compute_dtype: str = "fp16"
        self.fuse_activation_quant: bool = True
        self.act_mode: str = "per_tensor"
        self.act_group_size: int = 32
        self.token_outlier_bypass: bool = False
        self.dcrp_tau = None
        self.dcrp_zero_ratio = None
        self.dstg_clip_percentile = None

        self.register_buffer("bias_fp", None)
        self.register_buffer("smooth_scale", None)
        self.register_buffer("rot_sign", None)
        self.register_buffer("rot_block", torch.tensor(0, dtype=torch.int32))
        self.rot_block_int: int = 0

        # weight int8 transposed: [K, N]
        self.register_buffer("w_q_t", None)

        # packed W4 weight as saved in checkpoints: flat uint8 row-major [N, K]
        self.register_buffer("w_q_packed", None)
        self.register_buffer("w_q_shape", None)
        self.use_packed_w4: bool = False

        # non-group scale: [N] or scalar
        self.register_buffer("w_scale_vec", None)

        # group scale: [N, G]
        self.register_buffer("w_scale_group", None)
        self.register_buffer("w_group_meta", None)  # int32 [group_size, in_features, padded_in]

        # activation scale (usually scalar)
        self.register_buffer("a_scale", None)
        self.register_buffer("observed_absmax", torch.tensor(0.0, dtype=torch.float32))
        self.observe_activation: bool = False

        # cached fp16 weight for fallback: [N, K]
        self.register_buffer("w_fp16", None)

        self._gemm_meta = make_qgemm_meta_for_current_gpu(out_dtype=out_dtype, grouped=False)
        self._gemm_meta_group = make_qgemm_meta_for_current_gpu(out_dtype=out_dtype, grouped=True)

    def reset_activation_observer(self) -> None:
        self.observe_activation = True
        if self.observed_absmax is not None:
            self.observed_absmax.zero_()

    def freeze_activation_observer(self) -> bool:
        self.observe_activation = False
        if str(self.act_mode).lower() in ("per_dstg_group", "per_token_group", "tokengroup", "tgq"):
            return False
        if self.observed_absmax is None or float(self.observed_absmax.detach().cpu()) <= 0.0:
            return False
        _, qmax = _qmin_qmax(self.a_bits)
        self.a_scale = (self.observed_absmax.detach().to(torch.float32) / float(qmax)).clamp(min=1e-8)
        return True

    def _observe_activation(self, x: torch.Tensor) -> None:
        if not self.observe_activation:
            return
        cur = x.detach().float().abs().max()
        if self.observed_absmax.device != x.device:
            self.observed_absmax = self.observed_absmax.to(device=x.device)
        self.observed_absmax.copy_(torch.maximum(self.observed_absmax, cur))

    @staticmethod
    def _extract_int8_weight_from_quantlinear(ql: QuantLinear) -> Tuple[torch.Tensor, Dict[str, Any]]:
        w_bits = int(ql.w_bits)
        is_group = (ql.w_group_size is not None)

        if is_group:
            meta = ql.w_group_meta  # [group_size, in_features, padded_in]
            group_size = int(meta[0].item())
            in_features = int(meta[1].item())
            padded_in = int(meta[2].item())

            if w_bits == 4:
                shape = tuple(int(x.item()) for x in ql.w_q_shape)
                w_q = unpack_int4(ql.w_q_packed, shape).to(torch.int8)
            else:
                w_q = ql.w_q_int8.to(torch.int8)

            if w_q.shape[1] != padded_in:
                if w_q.shape[1] < padded_in:
                    w_q = F.pad(w_q, (0, padded_in - w_q.shape[1]), value=0)
                else:
                    w_q = w_q[:, :padded_in]

            scale_group = ql.w_scale_group.to(torch.float32).contiguous()  # [out, G]
            info = {
                "is_group": True,
                "group_size": group_size,
                "in_features": in_features,
                "padded_in": padded_in,
                "scale_group": scale_group,
            }
            return w_q, info

        else:
            if w_bits == 4:
                shape = tuple(int(x.item()) for x in ql.w_q_shape)
                w_q = unpack_int4(ql.w_q_packed, shape).to(torch.int8)
            else:
                w_q = ql.w_q_int8.to(torch.int8)

            scale_vec = ql.w_scale.to(torch.float32).contiguous()
            info = {
                "is_group": False,
                "scale_vec": scale_vec,
                "in_features": int(ql.in_features),
                "padded_in": int(ql.in_features),
            }
            return w_q, info

    @classmethod
    @torch.no_grad()
    def from_quantlinear(cls, ql: QuantLinear, out_dtype: Optional[torch.dtype] = None) -> "TritonQuantLinear":
        out_dtype = out_dtype or _get_compute_dtype(getattr(ql, "compute_dtype", "fp16"))
        mod = cls(out_dtype=out_dtype)

        mod.in_features = int(ql.in_features)
        mod.out_features = int(ql.out_features)
        mod.w_bits = int(ql.w_bits)
        mod.a_bits = int(ql.a_bits)
        mod.act_per_channel = bool(getattr(ql, "act_per_channel", False))
        mod.w_group_size = int(ql.w_group_size) if ql.w_group_size is not None else None
        mod.a_clip_percentile = getattr(ql, "a_clip_percentile", None)
        mod.compute_dtype = getattr(ql, "compute_dtype", "fp16")
        mod.act_mode = str(getattr(ql, "act_mode", "per_tensor")).lower()
        mod.act_group_size = int(getattr(ql, "act_group_size", 32))
        mod.token_outlier_bypass = bool(getattr(ql, "token_outlier_bypass", False))
        mod.dcrp_tau = getattr(ql, "dcrp_tau", None)
        mod.dcrp_zero_ratio = getattr(ql, "dcrp_zero_ratio", None)
        mod.dstg_clip_percentile = getattr(ql, "dstg_clip_percentile", None)

        ql_bias_fp = getattr(ql, "bias_fp", None)
        ql_smooth_scale = getattr(ql, "smooth_scale", None)
        ql_rot_sign = getattr(ql, "rot_sign", None)
        ql_rot_block = getattr(ql, "rot_block", None)
        ql_a_scale = getattr(ql, "a_scale", None)

        mod.bias_fp = None if ql_bias_fp is None else ql_bias_fp.detach().to(torch.float32)
        mod.smooth_scale = None if ql_smooth_scale is None else ql_smooth_scale.detach().to(torch.float32)
        mod.rot_sign = None if ql_rot_sign is None else ql_rot_sign.detach().to(torch.float32)
        mod.rot_block = (
            ql_rot_block.detach().to(torch.int32)
            if ql_rot_block is not None
            else torch.tensor(0, dtype=torch.int32)
        )
        mod.rot_block_int = int(mod.rot_block.detach().cpu().item())

        mod.a_scale = None if ql_a_scale is None else ql_a_scale.detach().to(torch.float32)

        ql_w_q_packed = getattr(ql, "w_q_packed", None)
        ql_w_q_shape = getattr(ql, "w_q_shape", None)
        prefer_packed_w4 = os.environ.get("CODTDQ_USE_PACKED_W4", "0").strip().lower() in ("1", "true", "yes", "on")
        can_keep_packed_w4 = (
            prefer_packed_w4
            and mod.w_bits == 4
            and mod.w_group_size is None
            and ql_w_q_packed is not None
            and ql_w_q_shape is not None
        )

        if can_keep_packed_w4:
            shape = tuple(int(x.item()) for x in ql_w_q_shape)
            if len(shape) == 2 and shape == (mod.out_features, mod.in_features):
                dev = ql_w_q_packed.device
                mod.use_packed_w4 = True
                mod.w_q_packed = ql_w_q_packed.detach().to(device=dev, dtype=torch.uint8).contiguous()
                mod.w_q_shape = torch.tensor([shape[0], shape[1]], dtype=torch.int32, device=dev)
                mod.w_scale_vec = ql.w_scale.detach().to(device=dev, dtype=torch.float32).contiguous()
            else:
                can_keep_packed_w4 = False

        if not can_keep_packed_w4:
            w_q, info = cls._extract_int8_weight_from_quantlinear(ql)
            dev = w_q.device
            w_q = w_q.to(device=dev, dtype=torch.int8).contiguous()  # [out, K]
            mod.w_q_t = w_q.t().contiguous()  # [K, out]

            if info["is_group"]:
                group_size = int(info["group_size"])
                padded_in = int(info["padded_in"])
                in_features = int(info["in_features"])
                n_groups = padded_in // group_size

                scale_group = info["scale_group"].to(device=dev, dtype=torch.float32)
                # accept both [out, G] and [G, out]
                if scale_group.shape == (mod.out_features, n_groups):
                    scale_group = scale_group.contiguous()
                elif scale_group.shape == (n_groups, mod.out_features):
                    scale_group = scale_group.t().contiguous()
                else:
                    raise ValueError(f"Unexpected w_scale_group shape {tuple(scale_group.shape)}, expected {(mod.out_features, n_groups)} or {(n_groups, mod.out_features)}")

                mod.w_scale_group = scale_group
                mod.w_group_meta = torch.tensor([group_size, in_features, padded_in], dtype=torch.int32, device=dev)
            else:
                mod.w_scale_vec = info["scale_vec"].to(device=dev, dtype=torch.float32).contiguous()

            # cached fp16 weight for fallback. W4 non-group kernels deliberately
            # skip this to reduce resident inference memory; unsupported
            # fallback paths raise explicitly instead of silently reintroducing
            # fp16 weights.
            if not (mod.w_bits == 4 and mod.w_group_size is None):
                try:
                    mod.w_fp16 = ql._dequant_weight().to(torch.float16).contiguous()
                except Exception:
                    mod.w_fp16 = None

        return mod

    def _maybe_apply_rotation_and_smooth(self, x: torch.Tensor) -> torch.Tensor:
        if self.rot_sign is not None and self.rot_block_int > 0:
            sign = self.rot_sign.to(device=x.device, dtype=x.dtype)
            if x.ndim >= 2:
                x = x * sign.view(1, *([1] * (x.ndim - 2)), -1)
            else:
                x = x * sign
            x = hadamard_blockwise(x, self.rot_block_int)

        if self.smooth_scale is not None:
            s = self.smooth_scale.to(device=x.device, dtype=x.dtype)
            if x.ndim >= 2:
                x = x * s.view(1, *([1] * (x.ndim - 2)), -1)
            else:
                x = x * s
        return x

    def _fallback_weight_fp16(self) -> torch.Tensor:
        if self.w_fp16 is not None:
            return self.w_fp16
        if self.w_q_t is not None:
            return self.w_q_t.t().to(torch.float16)
        raise RuntimeError("Packed W4 TritonQuantLinear has no fp16 fallback weight resident.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._maybe_apply_rotation_and_smooth(x)

        # Triton fast path only supports per-tensor activation quant
        # Triton kernels here assume activation scale is a scalar (per-tensor).
        # If a_scale is per-channel (vector), using Triton will be numerically wrong.
        use_triton = (
            TRITON_AVAILABLE
            and (not self.act_per_channel)
            and (self.a_scale is None or self.a_scale.numel() == 1)
        )

        if not use_triton:
            W = self._fallback_weight_fp16()

            if self.a_bits < 16:
                # keep your original fallback quant-dequant behavior
                if self.a_scale is None:
                    q, used_scale = quantize_activation_int8(
                        x, bits=self.a_bits, scale=None, per_channel=False, ch_axis=-1, clip_percentile=self.a_clip_percentile
                    )
                else:
                    q, used_scale = quantize_activation_int8(
                        x,
                        bits=self.a_bits,
                        scale=self.a_scale,
                        per_channel=(self.a_scale.numel() != 1),
                        ch_axis=-1,
                        clip_percentile=self.a_clip_percentile,
                    )
                x_deq = q.to(torch.float16) * used_scale.to(torch.float16)
            else:
                x_deq = x.to(torch.float16)

            b = None if self.bias_fp is None else self.bias_fp.to(device=x.device, dtype=torch.float16)
            return F.linear(x_deq, W.to(torch.float16), b)


        # Triton path
        orig_shape = x.shape
        K = orig_shape[-1]
        x2d = x.view(-1, K)
        self._observe_activation(x2d)

        if self.a_bits >= 16:
            raise NotImplementedError("a_bits>=16: use fallback")

        act_mode = str(self.act_mode).lower()
        bias = None if self.bias_fp is None else self.bias_fp.to(device=x.device, dtype=torch.float32)

        if act_mode in ("per_dstg_group", "per_token_group", "tokengroup", "tgq"):
            if (
                self.w_group_meta is None
                and (not self.token_outlier_bypass)
                and self.dcrp_tau is None
                and self.dcrp_zero_ratio is None
                and self.dstg_clip_percentile is None
            ):
                if self.use_packed_w4 and self.w_q_packed is not None:
                    out2d = qgemm_act_group_w4packed_from_fp(
                        x2d,
                        self.w_q_packed.to(device=x.device),
                        self.out_features,
                        K,
                        self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                        group_size=self.act_group_size,
                        a_bits=self.a_bits,
                        bias=bias,
                        meta=self._gemm_meta_group,
                    )
                elif int(self.act_group_size) <= 128:
                    out2d = qgemm_act_group32_from_fp(
                        x2d,
                        self.w_q_t.to(device=x.device),
                        self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                        group_size=self.act_group_size,
                        a_bits=self.a_bits,
                        bias=bias,
                        meta=self._gemm_meta_group,
                    )
                else:
                    out2d = qgemm_act_group_from_fp(
                        x2d,
                        self.w_q_t.to(device=x.device),
                        self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                        group_size=self.act_group_size,
                        a_bits=self.a_bits,
                        bias=bias,
                        meta=self._gemm_meta_group,
                    )
                return out2d.view(*orig_shape[:-1], self.out_features)

            # Unsupported DSTG extensions fall back to dequantized fp16 for
            # correctness rather than silently changing quantization semantics.
            W = self._fallback_weight_fp16()
            b = None if self.bias_fp is None else self.bias_fp.to(device=x.device, dtype=torch.float16)
            return F.linear(x.to(torch.float16), W.to(torch.float16), b)

        if self.a_scale is None:
            used_scale = activation_scale_scalar(
                x2d, bits=self.a_bits, scale=None, clip_percentile=self.a_clip_percentile
            )
        else:
            if self.a_scale.numel() != 1:
                q, used_scale = quantize_activation_int8(
                    x2d, bits=self.a_bits, scale=None, per_channel=True, ch_axis=-1, clip_percentile=self.a_clip_percentile
                )
            else:
                used_scale = activation_scale_scalar(
                    x2d, bits=self.a_bits, scale=self.a_scale, clip_percentile=self.a_clip_percentile
                )

        if self.a_scale is not None and self.a_scale.numel() != 1:
            # Per-channel activation scale is rare in this repo and remains on
            # the materialized-q fallback path for correctness.
            q, used_scale = quantize_activation_int8(
                x2d, bits=self.a_bits, scale=None, per_channel=True, ch_axis=-1, clip_percentile=self.a_clip_percentile
            )
            if self.w_group_meta is not None:
                group_size, _, padded_in = [int(v.item()) for v in self.w_group_meta]
                if padded_in > K:
                    q = F.pad(q, (0, padded_in - K), value=0)
                elif padded_in < K:
                    q = q[:, :padded_in]
                out2d = qgemm_group(
                    q,
                    self.w_q_t.to(device=x.device),
                    used_scale,
                    self.w_scale_group.to(device=x.device, dtype=torch.float32),
                    group_size=group_size,
                    bias=bias,
                    meta=self._gemm_meta_group,
                )
            else:
                if self.w_q_t is None:
                    raise RuntimeError("Packed W4 path does not support materialized per-channel activation fallback.")
                else:
                    out2d = qgemm_nogroup(
                        q,
                        self.w_q_t.to(device=x.device),
                        used_scale,
                        self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                        bias=bias,
                        meta=self._gemm_meta,
                    )
            return out2d.view(*orig_shape[:-1], self.out_features)

        if self.fuse_activation_quant and self.w_group_meta is not None:
            group_size = int(self.w_group_meta[0].item())
            out2d = qgemm_group_from_fp(
                x2d,
                self.w_q_t.to(device=x.device),
                used_scale,
                self.w_scale_group.to(device=x.device, dtype=torch.float32),
                group_size=group_size,
                a_bits=self.a_bits,
                bias=bias,
                meta=self._gemm_meta_group,
            )
        elif self.fuse_activation_quant:
            if self.use_packed_w4 and self.w_q_packed is not None:
                out2d = qgemm_nogroup_w4packed_from_fp(
                    x2d,
                    self.w_q_packed.to(device=x.device),
                    self.out_features,
                    K,
                    used_scale,
                    self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                    a_bits=self.a_bits,
                    bias=bias,
                    meta=self._gemm_meta,
                )
            else:
                out2d = qgemm_nogroup_from_fp(
                    x2d,
                    self.w_q_t.to(device=x.device),
                    used_scale,
                    self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                    a_bits=self.a_bits,
                    bias=bias,
                    meta=self._gemm_meta,
                )
        else:
            q, used_scale = quantize_activation_int8(
                x2d, bits=self.a_bits, scale=used_scale, per_channel=False, ch_axis=-1, clip_percentile=None
            )
            if self.w_group_meta is not None:
                group_size, _, padded_in = [int(v.item()) for v in self.w_group_meta]
                if padded_in > K:
                    q = F.pad(q, (0, padded_in - K), value=0)
                elif padded_in < K:
                    q = q[:, :padded_in]
                out2d = qgemm_group(
                    q,
                    self.w_q_t.to(device=x.device),
                    used_scale,
                    self.w_scale_group.to(device=x.device, dtype=torch.float32),
                    group_size=group_size,
                    bias=bias,
                    meta=self._gemm_meta_group,
                )
            else:
                if self.use_packed_w4 and self.w_q_packed is not None:
                    out2d = qgemm_nogroup_w4packed_from_fp(
                        x2d,
                        self.w_q_packed.to(device=x.device),
                        self.out_features,
                        K,
                        used_scale,
                        self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                        a_bits=self.a_bits,
                        bias=bias,
                        meta=self._gemm_meta,
                    )
                else:
                    out2d = qgemm_nogroup(
                        q,
                        self.w_q_t.to(device=x.device),
                        used_scale,
                        self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                        bias=bias,
                        meta=self._gemm_meta,
                    )

        return out2d.view(*orig_shape[:-1], self.out_features)


class CachedQuantConv2d(nn.Module):
    """QuantConv2d replacement that caches dequantized weight once."""
    def __init__(self, qconv: QuantConv2d):
        super().__init__()
        self.w_bits = int(qconv.w_bits)
        self.a_bits = int(qconv.a_bits)
        self.act_per_channel = bool(getattr(qconv, "act_per_channel", False))
        self.a_clip_percentile = getattr(qconv, "a_clip_percentile", None)

        self.stride = qconv.stride
        self.padding = qconv.padding
        self.dilation = qconv.dilation
        self.groups = qconv.groups
        self.compute_dtype = getattr(qconv, "compute_dtype", "fp16")
        self.fuse_activation_quant: bool = True

        qconv_bias_fp = getattr(qconv, "bias_fp", None)
        qconv_smooth_scale = getattr(qconv, "smooth_scale", None)
        qconv_a_scale = getattr(qconv, "a_scale", None)

        self.register_buffer("bias_fp", None if qconv_bias_fp is None else qconv_bias_fp.detach().to(torch.float32))
        self.register_buffer("smooth_scale", None if qconv_smooth_scale is None else qconv_smooth_scale.detach().to(torch.float32))
        self.register_buffer("a_scale", None if qconv_a_scale is None else qconv_a_scale.detach().to(torch.float32))
        self.register_buffer("observed_absmax", torch.tensor(0.0, dtype=torch.float32))
        self.observe_activation: bool = False

        self.register_buffer("w_fp16", qconv._dequant_weight().to(torch.float16).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.smooth_scale is not None:
            x = x * self.smooth_scale.to(device=x.device, dtype=x.dtype).view(1, -1, 1, 1)

        dtype = _get_compute_dtype(self.compute_dtype)
        x = x.to(dtype)

        # Speed-priority fallback: keep cached conv path in mixed precision only.
        # Real low-bit kernels are still applied on Triton-supported subgraphs.

        b = None if self.bias_fp is None else self.bias_fp.to(device=x.device, dtype=dtype)
        W = self.w_fp16.to(device=x.device, dtype=dtype)
        return F.conv2d(x, W, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)


class TritonQuantConv2d1x1(nn.Module):
    """1x1 QuantConv2d -> GEMM + Triton."""
    def __init__(self, qconv: QuantConv2d, out_dtype: torch.dtype = torch.float16):
        super().__init__()
        assert qconv.groups == 1

        self.w_bits = int(qconv.w_bits)
        self.a_bits = int(qconv.a_bits)
        self.act_per_channel = bool(getattr(qconv, "act_per_channel", False))
        self.a_clip_percentile = getattr(qconv, "a_clip_percentile", None)
        self.compute_dtype = getattr(qconv, "compute_dtype", "fp16")
        self.fuse_activation_quant: bool = True

        qconv_bias_fp = getattr(qconv, "bias_fp", None)
        qconv_smooth_scale = getattr(qconv, "smooth_scale", None)
        qconv_a_scale = getattr(qconv, "a_scale", None)

        self.register_buffer("bias_fp", None if qconv_bias_fp is None else qconv_bias_fp.detach().to(torch.float32))
        self.register_buffer("smooth_scale", None if qconv_smooth_scale is None else qconv_smooth_scale.detach().to(torch.float32))
        self.register_buffer("a_scale", None if qconv_a_scale is None else qconv_a_scale.detach().to(torch.float32))

        self.use_packed_w4: bool = False
        self.register_buffer("w_q_packed", None)
        self.register_buffer("w_q_shape", None)
        self.register_buffer("w_q_t", None)

        prefer_packed_w4 = os.environ.get("CODTDQ_USE_PACKED_W4", "0").strip().lower() in ("1", "true", "yes", "on")
        if prefer_packed_w4 and self.w_bits == 4 and getattr(qconv, "w_q_packed", None) is not None:
            shape = tuple(int(x.item()) for x in qconv.w_q_shape)
            if len(shape) == 4:
                out_ch, in_ch, kh, kw = shape
                if (kh, kw) != (1, 1):
                    raise ValueError(f"TritonQuantConv2d1x1 got non-1x1 packed shape {shape}")
            elif len(shape) == 2:
                out_ch, in_ch = shape
            else:
                raise ValueError(f"Unexpected packed conv weight shape {shape}")
            self.in_channels = int(in_ch)
            self.out_channels = int(out_ch)
            self.use_packed_w4 = True
            self.w_q_packed = qconv.w_q_packed.detach().to(dtype=torch.uint8).contiguous()
            self.w_q_shape = torch.tensor([self.out_channels, self.in_channels], dtype=torch.int32, device=self.w_q_packed.device)
            self.register_buffer("w_fp16", None)
        else:
            W_fp = None
            if self.w_bits == 4:
                shape = tuple(int(x.item()) for x in qconv.w_q_shape)
                w_q = unpack_int4(qconv.w_q_packed, shape).to(torch.int8)
                if len(shape) == 4:
                    out_ch, in_ch, kh, kw = shape
                    if (kh, kw) != (1, 1):
                        raise ValueError(f"TritonQuantConv2d1x1 got non-1x1 packed shape {shape}")
                elif len(shape) == 2:
                    out_ch, in_ch = shape
                else:
                    raise ValueError(f"Unexpected packed conv weight shape {shape}")
                self.in_channels = int(in_ch)
                self.out_channels = int(out_ch)
            else:
                W_fp = qconv._dequant_weight()
                if W_fp.ndim == 4:
                    W_fp = W_fp[:, :, 0, 0]
                out_ch, in_ch = W_fp.shape
                self.in_channels = int(in_ch)
                self.out_channels = int(out_ch)
                w_q = qconv.w_q_int8.to(torch.int8)

            if w_q.ndim == 4:
                w_q = w_q[:, :, 0, 0]
            w_q = w_q.contiguous()  # [out,in]
            self.w_q_t = w_q.t().contiguous()  # [in,out]
            if W_fp is None:
                self.register_buffer("w_fp16", None)
            else:
                self.register_buffer("w_fp16", W_fp.to(torch.float16).contiguous())

        self.register_buffer("w_scale_vec", qconv.w_scale.detach().to(torch.float32).contiguous())
        self.register_buffer("observed_absmax", torch.tensor(0.0, dtype=torch.float32))
        self.observe_activation: bool = False
        self._gemm_meta = make_qgemm_meta_for_current_gpu(out_dtype=out_dtype, grouped=False)

    def reset_activation_observer(self) -> None:
        self.observe_activation = True
        if self.observed_absmax is not None:
            self.observed_absmax.zero_()

    def freeze_activation_observer(self) -> bool:
        self.observe_activation = False
        if self.observed_absmax is None or float(self.observed_absmax.detach().cpu()) <= 0.0:
            return False
        _, qmax = _qmin_qmax(self.a_bits)
        self.a_scale = (self.observed_absmax.detach().to(torch.float32) / float(qmax)).clamp(min=1e-8)
        return True

    def _observe_activation(self, x: torch.Tensor) -> None:
        if not self.observe_activation:
            return
        cur = x.detach().float().abs().max()
        if self.observed_absmax.device != x.device:
            self.observed_absmax = self.observed_absmax.to(device=x.device)
        self.observed_absmax.copy_(torch.maximum(self.observed_absmax, cur))

    def _fallback_conv_weight_fp16(self) -> torch.Tensor:
        if self.w_fp16 is None:
            raise RuntimeError("Packed W4 TritonQuantConv2d1x1 has no fp16 fallback weight resident.")
        return self.w_fp16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.smooth_scale is not None:
            x = x * self.smooth_scale.to(device=x.device, dtype=x.dtype).view(1, -1, 1, 1)

        if (not TRITON_AVAILABLE) or self.act_per_channel:
            dtype = _get_compute_dtype(self.compute_dtype)
            b = None if self.bias_fp is None else self.bias_fp.to(device=x.device, dtype=dtype)
            W_fp16 = self._fallback_conv_weight_fp16()
            return F.conv2d(x.to(dtype), W_fp16.to(device=x.device, dtype=dtype).view(self.out_channels, self.in_channels, 1, 1), b)

        B, C, H, W = x.shape
        assert C == self.in_channels
        M = B * H * W

        x2d = x.permute(0, 2, 3, 1).contiguous().view(M, C)
        self._observe_activation(x2d)

        if self.a_scale is None:
            used_scale = activation_scale_scalar(
                x2d, bits=self.a_bits, scale=None, clip_percentile=self.a_clip_percentile
            )
        else:
            if self.a_scale.numel() != 1:
                dtype = _get_compute_dtype(self.compute_dtype)
                b = None if self.bias_fp is None else self.bias_fp.to(device=x.device, dtype=dtype)
                W_fp16 = self._fallback_conv_weight_fp16()
                return F.conv2d(x.to(dtype), W_fp16.to(device=x.device, dtype=dtype).view(self.out_channels, self.in_channels, 1, 1), b)
            used_scale = activation_scale_scalar(
                x2d, bits=self.a_bits, scale=self.a_scale, clip_percentile=self.a_clip_percentile
            )

        bias = None if self.bias_fp is None else self.bias_fp.to(device=x.device, dtype=torch.float32)

        if self.fuse_activation_quant:
            if self.use_packed_w4 and self.w_q_packed is not None:
                out2d = qgemm_nogroup_w4packed_from_fp(
                    x2d,
                    self.w_q_packed.to(device=x.device),
                    self.out_channels,
                    C,
                    used_scale,
                    self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                    a_bits=self.a_bits,
                    bias=bias,
                    meta=self._gemm_meta,
                )
            else:
                out2d = qgemm_nogroup_from_fp(
                    x2d,
                    self.w_q_t.to(device=x.device),
                    used_scale,
                    self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                    a_bits=self.a_bits,
                    bias=bias,
                    meta=self._gemm_meta,
                )
        else:
            q, used_scale = quantize_activation_int8(
                x2d, bits=self.a_bits, scale=used_scale, per_channel=False, ch_axis=-1, clip_percentile=None
            )
            if self.use_packed_w4 and self.w_q_packed is not None:
                out2d = qgemm_nogroup_w4packed_from_fp(
                    x2d,
                    self.w_q_packed.to(device=x.device),
                    self.out_channels,
                    C,
                    used_scale,
                    self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                    a_bits=self.a_bits,
                    bias=bias,
                    meta=self._gemm_meta,
                )
            else:
                out2d = qgemm_nogroup(
                    q,
                    self.w_q_t.to(device=x.device),
                    used_scale,
                    self.w_scale_vec.to(device=x.device, dtype=torch.float32),
                    bias=bias,
                    meta=self._gemm_meta,
                )

        return out2d.view(B, H, W, self.out_channels).permute(0, 3, 1, 2).contiguous()


class CachedQuantConv1d(nn.Module):
    """QuantConv1d replacement that caches dequantized weight once."""
    def __init__(self, qconv: QuantConv1d):
        super().__init__()
        self.w_bits = int(qconv.w_bits)
        self.a_bits = int(qconv.a_bits)
        self.act_per_channel = bool(getattr(qconv, "act_per_channel", False))
        self.a_clip_percentile = getattr(qconv, "a_clip_percentile", None)

        self.stride = qconv.stride
        self.padding = qconv.padding
        self.dilation = qconv.dilation
        self.groups = qconv.groups
        self.compute_dtype = getattr(qconv, "compute_dtype", "fp16")

        qconv_bias_fp = getattr(qconv, "bias_fp", None)
        qconv_a_scale = getattr(qconv, "a_scale", None)

        self.register_buffer("bias_fp", None if qconv_bias_fp is None else qconv_bias_fp.detach().to(torch.float32))
        self.register_buffer("a_scale", None if qconv_a_scale is None else qconv_a_scale.detach().to(torch.float32))
        self.register_buffer("w_fp16", qconv._dequant_weight().to(torch.float16).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = _get_compute_dtype(self.compute_dtype)
        x = x.to(dtype)

        # Speed-priority fallback: keep cached conv path in mixed precision only.

        b = None if self.bias_fp is None else self.bias_fp.to(device=x.device, dtype=dtype)
        W = self.w_fp16.to(device=x.device, dtype=dtype)
        return F.conv1d(x, W, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)


def _get_parent_by_name(model: nn.Module, full_name: str) -> Tuple[nn.Module, str]:
    parts = full_name.split(".")
    if len(parts) == 1:
        return model, parts[0]
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


@torch.no_grad()
def prepare_real_quant_buffers_for_inference(model: nn.Module) -> Dict[str, int]:
    """Keep Triton scale/bias buffers in fp32 after the rest of the model is half.

    `model.to(dtype=torch.float16)` is useful for CFRN's non-quantized branches,
    but it also converts quantization scales to fp16. The real int kernels need
    fp32 scales, so converting them once here avoids per-forward `aten::to` copies.
    """
    changed = 0
    checked = 0
    fp32_names = ("bias_fp", "w_scale_vec", "w_scale_group", "a_scale", "observed_absmax")
    for module in model.modules():
        if not isinstance(module, (TritonQuantLinear, TritonQuantConv2d1x1)):
            continue
        for name in fp32_names:
            tensor = getattr(module, name, None)
            if torch.is_tensor(tensor) and tensor.is_floating_point():
                checked += 1
                if tensor.dtype != torch.float32:
                    setattr(module, name, tensor.to(torch.float32))
                    changed += 1
    return {"checked": int(checked), "changed": int(changed)}


@torch.no_grad()
def convert_to_triton_accel(
    model: nn.Module,
    *,
    out_dtype: torch.dtype = torch.float16,
    verbose: bool = True,
) -> TritonAccelStats:
    """In-place convert Quant* modules into Triton/cached variants."""
    stats = TritonAccelStats(
        cuda_target=current_cuda_target(),
        gemm_meta={
            "nogroup": make_qgemm_meta_for_current_gpu(out_dtype=out_dtype, grouped=False).__dict__,
            "group": make_qgemm_meta_for_current_gpu(out_dtype=out_dtype, grouped=True).__dict__,
        },
    )

    for full_name, m in list(model.named_modules()):
        parent, child_name = _get_parent_by_name(model, full_name)

        if isinstance(m, QuantLinear):
            new_m = TritonQuantLinear.from_quantlinear(m, out_dtype=out_dtype)
            setattr(parent, child_name, new_m)
            if TRITON_AVAILABLE and (not new_m.act_per_channel):
                stats.linear_triton += 1
            else:
                stats.linear_fallback += 1

        elif isinstance(m, QuantConv2d):
            is_1x1 = (m.stride == (1, 1)) and (m.padding == (0, 0)) and (m.dilation == (1, 1)) and (m.groups == 1)

            # infer kernel_size from stored quant weight shape
            ksz = None
            if getattr(m, "w_q_shape", None) is not None:
                shape = tuple(int(x.item()) for x in m.w_q_shape)
                if len(shape) == 4:
                    ksz = (shape[2], shape[3])
            if ksz is None and getattr(m, "w_q_int8", None) is not None:
                if m.w_q_int8 is not None and m.w_q_int8.ndim == 4:
                    ksz = (m.w_q_int8.shape[2], m.w_q_int8.shape[3])

            if is_1x1 and (ksz == (1, 1)):
                setattr(parent, child_name, TritonQuantConv2d1x1(m, out_dtype=out_dtype))
                stats.conv1x1_triton += 1
            else:
                setattr(parent, child_name, CachedQuantConv2d(m))
                stats.conv_cached += 1

        elif isinstance(m, QuantConv1d):
            setattr(parent, child_name, CachedQuantConv1d(m))
            stats.conv1d_cached += 1

    if verbose:
        print("[TritonAccel] TRITON_AVAILABLE:", TRITON_AVAILABLE)
        print("[TritonAccel] target:", stats.cuda_target)
        print("[TritonAccel] launch_meta:", stats.gemm_meta)
        print("[TritonAccel] replaced:",
              f"QuantLinear(triton)={stats.linear_triton}, QuantLinear(fallback)={stats.linear_fallback}, "
              f"QuantConv2d(1x1 triton)={stats.conv1x1_triton}, QuantConv2d(cached)={stats.conv_cached}, "
              f"QuantConv1d(cached)={stats.conv1d_cached}")
    return stats
