# -*- coding: utf-8 -*-
"""
Triton kernels for quantized (int4/int8) GEMM used by CFRN QuantLinear / 1x1 Conv.

Design goals:
- Focus on W4A4 (int4 weight, int4 activation), but also support W4A8 and W8A8.
- Support per-channel weight scale (common) and group-wise weight scale (GPTQ/QuIP/SpinQuant-like).
- Keep outputs in fp16/fp32 (post-dequant) so the rest of the model stays unchanged.

Notes:
- Runtime launch metadata is selected in `triton_qmodules.py` from the active CUDA
  device. On Ada / RTX 4090 this keeps real integer GEMM on int8 TensorCore paths.
- W4 values are unpacked into int8 containers before GEMM; this is still a real
  integer dot product path, not fake quantization / dequantized fp GEMM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

# Triton is optional: allow functional fallback if not installed.
try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    TRITON_AVAILABLE = False
    triton = None
    tl = None


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


# -----------------------------
# Kernel: per-channel/per-tensor
# -----------------------------
if TRITON_AVAILABLE:

    @triton.jit
    def qgemm_nogroup_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        scale_a_ptr,        # *fp32 scalar
        scale_w_ptr,        # *fp32 vector (N,) or scalar (len=1)
        bias_ptr,           # *fp32 vector (N,) or nullptr
        SCALE_W_IS_SCALAR: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N

        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)

        # pointers for the first k-block
        a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

        # K loop (dynamic)
        for k in range(0, K, BLOCK_K):
            k_mask = (k + offs_k) < K
            a = tl.load(a_ptrs + k * stride_ak, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0).to(tl.int8)
            b = tl.load(b_ptrs + k * stride_bk, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0).to(tl.int8)
            acc += tl.dot(a, b)
            # acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)



        scale_a = tl.load(scale_a_ptr).to(tl.float32)
        acc_f = acc.to(tl.float32) * scale_a

        if SCALE_W_IS_SCALAR:
            sw = tl.load(scale_w_ptr).to(tl.float32)
            acc_f *= sw
        else:
            sw = tl.load(scale_w_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f *= sw[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += bias[None, :]

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if OUT_FP16:
            tl.store(c_ptrs, acc_f.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
        else:
            tl.store(c_ptrs, acc_f.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    @triton.jit
    def qgemm_nogroup_fp_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        scale_a_ptr,        # *fp32 scalar
        scale_w_ptr,        # *fp32 vector (N,) or scalar (len=1)
        bias_ptr,           # *fp32 vector (N,) or nullptr
        SCALE_W_IS_SCALAR: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N

        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        inv_scale_a = 1.0 / tl.load(scale_a_ptr).to(tl.float32)

        a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

        for k in range(0, K, BLOCK_K):
            k_mask = (k + offs_k) < K
            a_f = tl.load(a_ptrs + k * stride_ak, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0).to(tl.float32)
            a_scaled = a_f * inv_scale_a
            a_i32 = tl.where(a_scaled >= 0.0, a_scaled + 0.5, a_scaled - 0.5).to(tl.int32)
            a_i32 = tl.minimum(tl.maximum(a_i32, QMIN), QMAX)
            a = a_i32.to(tl.int8)
            b = tl.load(b_ptrs + k * stride_bk, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0).to(tl.int8)
            acc += tl.dot(a, b)

        scale_a = tl.load(scale_a_ptr).to(tl.float32)
        acc_f = acc.to(tl.float32) * scale_a

        if SCALE_W_IS_SCALAR:
            sw = tl.load(scale_w_ptr).to(tl.float32)
            acc_f *= sw
        else:
            sw = tl.load(scale_w_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f *= sw[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += bias[None, :]

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if OUT_FP16:
            tl.store(c_ptrs, acc_f.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
        else:
            tl.store(c_ptrs, acc_f.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    @triton.jit
    def qgemm_nogroup_w4packed_fp_kernel(
        A_ptr, B_packed_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_cm, stride_cn,
        scale_a_ptr,        # *fp32 scalar
        scale_w_ptr,        # *fp32 vector (N,) or scalar (len=1)
        bias_ptr,           # *fp32 vector (N,) or nullptr
        SCALE_W_IS_SCALAR: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N

        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_k_inner = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        inv_scale_a = 1.0 / tl.load(scale_a_ptr).to(tl.float32)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + offs_k_inner
            k_mask = offs_k < K

            a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
            a_f = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0).to(tl.float32)
            a_scaled = a_f * inv_scale_a
            a_i32 = tl.where(a_scaled >= 0.0, a_scaled + 0.5, a_scaled - 0.5).to(tl.int32)
            a_i32 = tl.minimum(tl.maximum(a_i32, QMIN), QMAX)
            a = a_i32.to(tl.int8)

            flat_idx = offs_n[None, :] * K + offs_k[:, None]
            byte_idx = flat_idx // 2
            packed = tl.load(
                B_packed_ptr + byte_idx,
                mask=k_mask[:, None] & (offs_n[None, :] < N),
                other=0,
            ).to(tl.int32)
            lo = packed & 15
            hi = (packed >> 4) & 15
            nibble = tl.where((flat_idx & 1) == 0, lo, hi)
            b = (nibble - 8).to(tl.int8)

            acc += tl.dot(a, b)

        scale_a = tl.load(scale_a_ptr).to(tl.float32)
        acc_f = acc.to(tl.float32) * scale_a

        if SCALE_W_IS_SCALAR:
            sw = tl.load(scale_w_ptr).to(tl.float32)
            acc_f *= sw
        else:
            sw = tl.load(scale_w_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f *= sw[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += bias[None, :]

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if OUT_FP16:
            tl.store(c_ptrs, acc_f.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
        else:
            tl.store(c_ptrs, acc_f.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    # -----------------------------
    # Kernel: group-wise weight scale
    # -----------------------------
    @triton.jit
    def qgemm_group_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        scale_a_ptr,        # *fp32 scalar
        scale_w_ptr,        # fp32 matrix [N, G] row-major: scale_w[n, g]
        bias_ptr,           # *fp32 vector (N,) or nullptr
        N_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,  # K == N_GROUPS * GROUP_SIZE (we ensure via padding)
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)

        acc_f = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        scale_a = tl.load(scale_a_ptr).to(tl.float32)

        for g in range(0, N_GROUPS):
            k0 = g * GROUP_SIZE
            offs_k = k0 + tl.arange(0, GROUP_SIZE)

            a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

            a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0).to(tl.int8)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0).to(tl.int8)

            acc_int = tl.dot(a, b).to(tl.float32)
            sw = tl.load(scale_w_ptr + offs_n * N_GROUPS + g, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += acc_int * sw[None, :]

        acc_f *= scale_a

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += bias[None, :]

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if OUT_FP16:
            tl.store(c_ptrs, acc_f.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
        else:
            tl.store(c_ptrs, acc_f.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    @triton.jit
    def qgemm_group_fp_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K_ACT, K_PADDED,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        scale_a_ptr,        # *fp32 scalar
        scale_w_ptr,        # fp32 matrix [N, G] row-major: scale_w[n, g]
        bias_ptr,           # *fp32 vector (N,) or nullptr
        N_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)

        acc_f = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        scale_a = tl.load(scale_a_ptr).to(tl.float32)
        inv_scale_a = 1.0 / scale_a

        for g in range(0, N_GROUPS):
            k0 = g * GROUP_SIZE
            offs_k = k0 + tl.arange(0, GROUP_SIZE)

            a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

            a_f = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < K_ACT),
                other=0.0,
            ).to(tl.float32)
            a_scaled = a_f * inv_scale_a
            a_i32 = tl.where(a_scaled >= 0.0, a_scaled + 0.5, a_scaled - 0.5).to(tl.int32)
            a_i32 = tl.minimum(tl.maximum(a_i32, QMIN), QMAX)
            a = a_i32.to(tl.int8)
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K_PADDED) & (offs_n[None, :] < N),
                other=0,
            ).to(tl.int8)

            acc_int = tl.dot(a, b).to(tl.float32)
            sw = tl.load(scale_w_ptr + offs_n * N_GROUPS + g, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += acc_int * sw[None, :]

        acc_f *= scale_a

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += bias[None, :]

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if OUT_FP16:
            tl.store(c_ptrs, acc_f.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
        else:
            tl.store(c_ptrs, acc_f.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    @triton.jit
    def qgemm_act_group_fp_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        scale_w_ptr,        # *fp32 vector (N,) or scalar (len=1)
        bias_ptr,           # *fp32 vector (N,) or nullptr
        SCALE_W_IS_SCALAR: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
        N_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N

        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)

        acc_f = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for g in range(0, N_GROUPS):
            k0 = g * GROUP_SIZE
            offs_inner = tl.arange(0, BLOCK_K)

            clip = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for kk in range(0, GROUP_SIZE, BLOCK_K):
                offs_k = k0 + kk + offs_inner
                a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
                k_mask = offs_k < K
                a_f = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0).to(tl.float32)
                clip = tl.maximum(clip, tl.max(tl.abs(a_f), axis=1))

            scale_a = tl.maximum(clip / QMAX, 1.0e-8)

            for kk in range(0, GROUP_SIZE, BLOCK_K):
                offs_k = k0 + kk + offs_inner
                a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
                b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
                k_mask = offs_k < K

                a_f = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0).to(tl.float32)
                a_scaled = a_f / scale_a[:, None]
                a_i32 = tl.where(a_scaled >= 0.0, a_scaled + 0.5, a_scaled - 0.5).to(tl.int32)
                a_i32 = tl.minimum(tl.maximum(a_i32, QMIN), QMAX)
                a = a_i32.to(tl.int8)

                b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0).to(tl.int8)
                acc_int = tl.dot(a, b).to(tl.float32)
                acc_f += acc_int * scale_a[:, None]

        if SCALE_W_IS_SCALAR:
            sw = tl.load(scale_w_ptr).to(tl.float32)
            acc_f *= sw
        else:
            sw = tl.load(scale_w_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f *= sw[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += bias[None, :]

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if OUT_FP16:
            tl.store(c_ptrs, acc_f.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
        else:
            tl.store(c_ptrs, acc_f.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    @triton.jit
    def qgemm_act_group32_fp_kernel(
        A_ptr, B_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cm, stride_cn,
        scale_w_ptr,        # *fp32 vector (N,) or scalar (len=1)
        bias_ptr,           # *fp32 vector (N,) or nullptr
        SCALE_W_IS_SCALAR: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
        N_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N

        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_inner = tl.arange(0, GROUP_SIZE)

        acc_f = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for g in range(0, N_GROUPS):
            offs_k = g * GROUP_SIZE + offs_inner
            k_mask = offs_k < K
            a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = B_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

            a_f = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0).to(tl.float32)
            clip = tl.max(tl.abs(a_f), axis=1)
            scale_a = tl.maximum(clip / QMAX, 1.0e-8)
            a_scaled = a_f / scale_a[:, None]
            a_i32 = tl.where(a_scaled >= 0.0, a_scaled + 0.5, a_scaled - 0.5).to(tl.int32)
            a_i32 = tl.minimum(tl.maximum(a_i32, QMIN), QMAX)
            a = a_i32.to(tl.int8)

            b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0).to(tl.int8)
            acc_int = tl.dot(a, b).to(tl.float32)
            acc_f += acc_int * scale_a[:, None]

        if SCALE_W_IS_SCALAR:
            sw = tl.load(scale_w_ptr).to(tl.float32)
            acc_f *= sw
        else:
            sw = tl.load(scale_w_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f *= sw[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += bias[None, :]

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if OUT_FP16:
            tl.store(c_ptrs, acc_f.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
        else:
            tl.store(c_ptrs, acc_f.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


    @triton.jit
    def qgemm_act_group_w4packed_fp_kernel(
        A_ptr, B_packed_ptr, C_ptr,
        M, N, K,
        stride_am, stride_ak,
        stride_cm, stride_cn,
        scale_w_ptr,        # *fp32 vector (N,) or scalar (len=1)
        bias_ptr,           # *fp32 vector (N,) or nullptr
        SCALE_W_IS_SCALAR: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_FP16: tl.constexpr,
        N_GROUPS: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        m0 = pid_m * BLOCK_M
        n0 = pid_n * BLOCK_N

        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)

        acc_f = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for g in range(0, N_GROUPS):
            k0 = g * GROUP_SIZE
            offs_inner = tl.arange(0, BLOCK_K)

            clip = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for kk in range(0, GROUP_SIZE, BLOCK_K):
                offs_k = k0 + kk + offs_inner
                a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
                k_mask = offs_k < K
                a_f = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0).to(tl.float32)
                clip = tl.maximum(clip, tl.max(tl.abs(a_f), axis=1))

            scale_a = tl.maximum(clip / QMAX, 1.0e-8)

            for kk in range(0, GROUP_SIZE, BLOCK_K):
                offs_k = k0 + kk + offs_inner
                a_ptrs = A_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
                k_mask = offs_k < K

                a_f = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0).to(tl.float32)
                a_scaled = a_f / scale_a[:, None]
                a_i32 = tl.where(a_scaled >= 0.0, a_scaled + 0.5, a_scaled - 0.5).to(tl.int32)
                a_i32 = tl.minimum(tl.maximum(a_i32, QMIN), QMAX)
                a = a_i32.to(tl.int8)

                flat_idx = offs_n[None, :] * K + offs_k[:, None]
                byte_idx = flat_idx // 2
                packed = tl.load(
                    B_packed_ptr + byte_idx,
                    mask=k_mask[:, None] & (offs_n[None, :] < N),
                    other=0,
                ).to(tl.int32)
                lo = packed & 15
                hi = (packed >> 4) & 15
                nibble = tl.where((flat_idx & 1) == 0, lo, hi)
                b = (nibble - 8).to(tl.int8)

                acc_int = tl.dot(a, b).to(tl.float32)
                acc_f += acc_int * scale_a[:, None]

        if SCALE_W_IS_SCALAR:
            sw = tl.load(scale_w_ptr).to(tl.float32)
            acc_f *= sw
        else:
            sw = tl.load(scale_w_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f *= sw[None, :]

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0).to(tl.float32)
            acc_f += bias[None, :]

        c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        if OUT_FP16:
            tl.store(c_ptrs, acc_f.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
        else:
            tl.store(c_ptrs, acc_f.to(tl.float32), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@dataclass
class QGemmMeta:
    """Metadata for launching kernels."""
    out_dtype: torch.dtype = torch.float16
    block_m: int = 128
    block_n: int = 128
    block_k: int = 32  # only for nogroup kernel
    num_warps: int = 8
    num_stages: int = 4


def qgemm_nogroup(
    a_int8: torch.Tensor,               # [M, K] int8
    b_int8_t: torch.Tensor,             # [K, N] int8 (weight transposed)
    scale_a: torch.Tensor,              # scalar float (on GPU)
    scale_w: torch.Tensor,              # [N] float OR scalar float
    bias: Optional[torch.Tensor] = None,
    meta: Optional[QGemmMeta] = None,
) -> torch.Tensor:
    """
    Per-channel / per-tensor scaling:
      Y = (Aq @ Wq) * scale_a * scale_w + bias
    where scale_w is per-output-channel (N,) or scalar.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available. Please `pip install triton` or disable --triton.")

    assert a_int8.dtype == torch.int8
    assert b_int8_t.dtype == torch.int8
    assert a_int8.is_cuda and b_int8_t.is_cuda

    meta = meta or QGemmMeta()
    M, K = a_int8.shape
    K2, N = b_int8_t.shape
    assert K2 == K, (K2, K)

    out = torch.empty((M, N), device=a_int8.device, dtype=meta.out_dtype)

    scale_a = scale_a.to(device=a_int8.device, dtype=torch.float32)
    scale_w = scale_w.to(device=a_int8.device, dtype=torch.float32)

    scale_w_is_scalar = (scale_w.numel() == 1)
    has_bias = bias is not None
    if bias is None:
        bias = torch.empty((1,), device=a_int8.device, dtype=torch.float32)

    grid = (_ceil_div(M, meta.block_m), _ceil_div(N, meta.block_n))

    qgemm_nogroup_kernel[grid](
        a_int8, b_int8_t, out,
        M, N, K,
        a_int8.stride(0), a_int8.stride(1),
        b_int8_t.stride(0), b_int8_t.stride(1),
        out.stride(0), out.stride(1),
        scale_a,
        scale_w,
        bias,
        SCALE_W_IS_SCALAR=scale_w_is_scalar,
        HAS_BIAS=has_bias,
        OUT_FP16=(meta.out_dtype == torch.float16),
        BLOCK_M=meta.block_m, BLOCK_N=meta.block_n, BLOCK_K=meta.block_k,
        num_warps=meta.num_warps,
        num_stages=meta.num_stages,
    )
    return out


def qgemm_nogroup_from_fp(
    a_fp: torch.Tensor,                 # [M, K] fp16/fp32
    b_int8_t: torch.Tensor,             # [K, N] int8 (weight transposed)
    scale_a: torch.Tensor,              # scalar float (on GPU)
    scale_w: torch.Tensor,              # [N] float OR scalar float
    *,
    a_bits: int,
    bias: Optional[torch.Tensor] = None,
    meta: Optional[QGemmMeta] = None,
) -> torch.Tensor:
    """Fused activation quantization + int GEMM.

    This avoids materializing an intermediate int8 activation matrix. The dot
    product is still integer: fp activations are quantized inside the Triton tile
    and multiplied by int8 weights.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available. Please `pip install triton` or disable --triton.")

    assert b_int8_t.dtype == torch.int8
    assert a_fp.is_cuda and b_int8_t.is_cuda

    meta = meta or QGemmMeta()
    M, K = a_fp.shape
    K2, N = b_int8_t.shape
    assert K2 == K, (K2, K)

    qmin = -(1 << (int(a_bits) - 1))
    qmax = (1 << (int(a_bits) - 1)) - 1
    out = torch.empty((M, N), device=a_fp.device, dtype=meta.out_dtype)

    scale_a = scale_a.to(device=a_fp.device, dtype=torch.float32)
    scale_w = scale_w.to(device=a_fp.device, dtype=torch.float32)

    scale_w_is_scalar = (scale_w.numel() == 1)
    has_bias = bias is not None
    if bias is None:
        bias = torch.empty((1,), device=a_fp.device, dtype=torch.float32)

    grid = (_ceil_div(M, meta.block_m), _ceil_div(N, meta.block_n))

    qgemm_nogroup_fp_kernel[grid](
        a_fp, b_int8_t, out,
        M, N, K,
        a_fp.stride(0), a_fp.stride(1),
        b_int8_t.stride(0), b_int8_t.stride(1),
        out.stride(0), out.stride(1),
        scale_a,
        scale_w,
        bias,
        SCALE_W_IS_SCALAR=scale_w_is_scalar,
        HAS_BIAS=has_bias,
        OUT_FP16=(meta.out_dtype == torch.float16),
        QMIN=qmin,
        QMAX=qmax,
        BLOCK_M=meta.block_m, BLOCK_N=meta.block_n, BLOCK_K=meta.block_k,
        num_warps=meta.num_warps,
        num_stages=meta.num_stages,
    )
    return out


def qgemm_nogroup_w4packed_from_fp(
    a_fp: torch.Tensor,                 # [M, K] fp16/fp32
    b_w4_packed: torch.Tensor,           # flat uint8 packed row-major [N, K]
    n_out: int,
    k_in: int,
    scale_a: torch.Tensor,              # scalar float (on GPU)
    scale_w: torch.Tensor,              # [N] float OR scalar float
    *,
    a_bits: int,
    bias: Optional[torch.Tensor] = None,
    meta: Optional[QGemmMeta] = None,
) -> torch.Tensor:
    """Fused activation quantization + GEMM with runtime-packed W4 weights.

    The checkpoint's two-values-per-byte W4 storage is kept as uint8. The kernel
    unpacks nibbles in registers and feeds int8 containers to the integer dot.
    This saves the resident unpacked int8 weight buffer and reduces weight load
    bandwidth, but it is not native int4 TensorCore MMA.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available. Please `pip install triton` or disable --triton.")

    assert b_w4_packed.dtype == torch.uint8
    assert a_fp.is_cuda and b_w4_packed.is_cuda

    meta = meta or QGemmMeta()
    M, K = a_fp.shape
    N = int(n_out)
    k_in = int(k_in)
    assert K == k_in, (K, k_in)
    if b_w4_packed.numel() < _ceil_div(N * K, 2):
        raise ValueError(f"Packed W4 buffer too small for shape {(N, K)}")

    qmin = -(1 << (int(a_bits) - 1))
    qmax = (1 << (int(a_bits) - 1)) - 1
    out = torch.empty((M, N), device=a_fp.device, dtype=meta.out_dtype)

    scale_a = scale_a.to(device=a_fp.device, dtype=torch.float32)
    scale_w = scale_w.to(device=a_fp.device, dtype=torch.float32)

    scale_w_is_scalar = (scale_w.numel() == 1)
    has_bias = bias is not None
    if bias is None:
        bias = torch.empty((1,), device=a_fp.device, dtype=torch.float32)

    grid = (_ceil_div(M, meta.block_m), _ceil_div(N, meta.block_n))

    qgemm_nogroup_w4packed_fp_kernel[grid](
        a_fp, b_w4_packed, out,
        M, N, K,
        a_fp.stride(0), a_fp.stride(1),
        out.stride(0), out.stride(1),
        scale_a,
        scale_w,
        bias,
        SCALE_W_IS_SCALAR=scale_w_is_scalar,
        HAS_BIAS=has_bias,
        OUT_FP16=(meta.out_dtype == torch.float16),
        QMIN=qmin,
        QMAX=qmax,
        BLOCK_M=meta.block_m, BLOCK_N=meta.block_n, BLOCK_K=meta.block_k,
        num_warps=meta.num_warps,
        num_stages=meta.num_stages,
    )
    return out


def qgemm_group(
    a_int8: torch.Tensor,               # [M, K] int8
    b_int8_t: torch.Tensor,             # [K, N] int8 (weight transposed)
    scale_a: torch.Tensor,              # scalar float (on GPU)
    scale_w_group: torch.Tensor,         # [N, G] float32 (row-major), where K == G*GROUP_SIZE
    group_size: int,
    bias: Optional[torch.Tensor] = None,
    meta: Optional[QGemmMeta] = None,
) -> torch.Tensor:
    """
    Group-wise scaling (GPTQ/QuIP/SpinQuant-like):
      Y = scale_a * sum_g ( (Aq_g @ Wq_g) * scale_w_group[:, g] ) + bias
    where Aq_g and Wq_g are slices of K for group g.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available. Please `pip install triton` or disable --triton.")

    assert a_int8.dtype == torch.int8
    assert b_int8_t.dtype == torch.int8
    assert a_int8.is_cuda and b_int8_t.is_cuda

    meta = meta or QGemmMeta()
    M, K = a_int8.shape
    K2, N = b_int8_t.shape
    assert K2 == K, (K2, K)

    group_size = int(group_size)
    assert K % group_size == 0, f"K={K} must be multiple of group_size={group_size} (pad your input)"
    n_groups = K // group_size

    out = torch.empty((M, N), device=a_int8.device, dtype=meta.out_dtype)

    scale_a = scale_a.to(device=a_int8.device, dtype=torch.float32)
    scale_w_group = scale_w_group.to(device=a_int8.device, dtype=torch.float32)

    # ensure layout [N, G]
    if scale_w_group.shape != (N, n_groups):
        raise ValueError(f"scale_w_group expected shape {(N, n_groups)}, got {tuple(scale_w_group.shape)}")

    has_bias = bias is not None
    if bias is None:
        bias = torch.empty((1,), device=a_int8.device, dtype=torch.float32)

    grid = (_ceil_div(M, meta.block_m), _ceil_div(N, meta.block_n))

    # NOTE: GROUP kernel uses GROUP_SIZE as constexpr.
    qgemm_group_kernel[grid](
        a_int8, b_int8_t, out,
        M, N, K,
        a_int8.stride(0), a_int8.stride(1),
        b_int8_t.stride(0), b_int8_t.stride(1),
        out.stride(0), out.stride(1),
        scale_a,
        scale_w_group,
        bias,
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        HAS_BIAS=has_bias,
        OUT_FP16=(meta.out_dtype == torch.float16),
        BLOCK_M=meta.block_m, BLOCK_N=meta.block_n,
        num_warps=meta.num_warps,
        num_stages=meta.num_stages,
    )
    return out


def qgemm_group_from_fp(
    a_fp: torch.Tensor,                 # [M, K_ACT] fp16/fp32
    b_int8_t: torch.Tensor,             # [K_PADDED, N] int8 (weight transposed)
    scale_a: torch.Tensor,              # scalar float (on GPU)
    scale_w_group: torch.Tensor,         # [N, G] float32
    group_size: int,
    *,
    a_bits: int,
    bias: Optional[torch.Tensor] = None,
    meta: Optional[QGemmMeta] = None,
) -> torch.Tensor:
    """Fused activation quantization + group-wise int GEMM."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available. Please `pip install triton` or disable --triton.")

    assert b_int8_t.dtype == torch.int8
    assert a_fp.is_cuda and b_int8_t.is_cuda

    meta = meta or QGemmMeta()
    M, k_act = a_fp.shape
    k_padded, N = b_int8_t.shape

    group_size = int(group_size)
    assert k_padded % group_size == 0, f"K={k_padded} must be multiple of group_size={group_size}"
    n_groups = k_padded // group_size

    if scale_w_group.shape != (N, n_groups):
        raise ValueError(f"scale_w_group expected shape {(N, n_groups)}, got {tuple(scale_w_group.shape)}")

    qmin = -(1 << (int(a_bits) - 1))
    qmax = (1 << (int(a_bits) - 1)) - 1
    out = torch.empty((M, N), device=a_fp.device, dtype=meta.out_dtype)

    scale_a = scale_a.to(device=a_fp.device, dtype=torch.float32)
    scale_w_group = scale_w_group.to(device=a_fp.device, dtype=torch.float32)

    has_bias = bias is not None
    if bias is None:
        bias = torch.empty((1,), device=a_fp.device, dtype=torch.float32)

    grid = (_ceil_div(M, meta.block_m), _ceil_div(N, meta.block_n))

    qgemm_group_fp_kernel[grid](
        a_fp, b_int8_t, out,
        M, N, k_act, k_padded,
        a_fp.stride(0), a_fp.stride(1),
        b_int8_t.stride(0), b_int8_t.stride(1),
        out.stride(0), out.stride(1),
        scale_a,
        scale_w_group,
        bias,
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        HAS_BIAS=has_bias,
        OUT_FP16=(meta.out_dtype == torch.float16),
        QMIN=qmin,
        QMAX=qmax,
        BLOCK_M=meta.block_m, BLOCK_N=meta.block_n,
        num_warps=meta.num_warps,
        num_stages=meta.num_stages,
    )
    return out


def qgemm_act_group_from_fp(
    a_fp: torch.Tensor,                 # [M, K] fp16/fp32
    b_int8_t: torch.Tensor,             # [K, N] int8
    scale_w: torch.Tensor,              # [N] float OR scalar float
    group_size: int,
    *,
    a_bits: int,
    bias: Optional[torch.Tensor] = None,
    meta: Optional[QGemmMeta] = None,
) -> torch.Tensor:
    """Fused DSTG/per-token-group activation quantization + int GEMM.

    Activation scale is computed per row and per K-group, matching
    QuantLinear(act_mode=per_dstg_group) when no extra DCRP/outlier path is used.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available. Please `pip install triton` or disable --triton.")

    assert b_int8_t.dtype == torch.int8
    assert a_fp.is_cuda and b_int8_t.is_cuda

    meta = meta or QGemmMeta()
    M, K = a_fp.shape
    K2, N = b_int8_t.shape
    assert K2 == K, (K2, K)

    group_size = int(group_size)
    n_groups = _ceil_div(K, group_size)
    qmin = -(1 << (int(a_bits) - 1))
    qmax = (1 << (int(a_bits) - 1)) - 1

    out = torch.empty((M, N), device=a_fp.device, dtype=meta.out_dtype)
    scale_w = scale_w.to(device=a_fp.device, dtype=torch.float32)
    scale_w_is_scalar = (scale_w.numel() == 1)

    has_bias = bias is not None
    if bias is None:
        bias = torch.empty((1,), device=a_fp.device, dtype=torch.float32)

    grid = (_ceil_div(M, meta.block_m), _ceil_div(N, meta.block_n))

    qgemm_act_group_fp_kernel[grid](
        a_fp, b_int8_t, out,
        M, N, K,
        a_fp.stride(0), a_fp.stride(1),
        b_int8_t.stride(0), b_int8_t.stride(1),
        out.stride(0), out.stride(1),
        scale_w,
        bias,
        SCALE_W_IS_SCALAR=scale_w_is_scalar,
        HAS_BIAS=has_bias,
        OUT_FP16=(meta.out_dtype == torch.float16),
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        BLOCK_K=meta.block_k,
        QMIN=qmin,
        QMAX=qmax,
        BLOCK_M=meta.block_m, BLOCK_N=meta.block_n,
        num_warps=meta.num_warps,
        num_stages=meta.num_stages,
    )
    return out


def qgemm_act_group32_from_fp(
    a_fp: torch.Tensor,                 # [M, K] fp16/fp32
    b_int8_t: torch.Tensor,             # [K, N] int8
    scale_w: torch.Tensor,              # [N] float OR scalar float
    group_size: int,
    *,
    a_bits: int,
    bias: Optional[torch.Tensor] = None,
    meta: Optional[QGemmMeta] = None,
) -> torch.Tensor:
    """Fast path for small DSTG/per-token groups.

    For COD-TDQ W4A4, group_size is 32. This kernel loads each activation group
    once, derives the row-wise group scale, quantizes, and immediately performs
    the integer dot. The generic kernel keeps a two-pass group loop so it can
    also handle larger groups without excessive register/shared-memory pressure.
    """
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available. Please `pip install triton` or disable --triton.")

    assert b_int8_t.dtype == torch.int8
    assert a_fp.is_cuda and b_int8_t.is_cuda

    meta = meta or QGemmMeta()
    M, K = a_fp.shape
    K2, N = b_int8_t.shape
    assert K2 == K, (K2, K)

    group_size = int(group_size)
    if group_size > 128:
        raise ValueError(f"qgemm_act_group32_from_fp only supports group_size <= 128, got {group_size}")

    n_groups = _ceil_div(K, group_size)
    qmin = -(1 << (int(a_bits) - 1))
    qmax = (1 << (int(a_bits) - 1)) - 1

    out = torch.empty((M, N), device=a_fp.device, dtype=meta.out_dtype)
    scale_w = scale_w.to(device=a_fp.device, dtype=torch.float32)
    scale_w_is_scalar = (scale_w.numel() == 1)

    has_bias = bias is not None
    if bias is None:
        bias = torch.empty((1,), device=a_fp.device, dtype=torch.float32)

    grid = (_ceil_div(M, meta.block_m), _ceil_div(N, meta.block_n))

    qgemm_act_group32_fp_kernel[grid](
        a_fp, b_int8_t, out,
        M, N, K,
        a_fp.stride(0), a_fp.stride(1),
        b_int8_t.stride(0), b_int8_t.stride(1),
        out.stride(0), out.stride(1),
        scale_w,
        bias,
        SCALE_W_IS_SCALAR=scale_w_is_scalar,
        HAS_BIAS=has_bias,
        OUT_FP16=(meta.out_dtype == torch.float16),
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        QMIN=qmin,
        QMAX=qmax,
        BLOCK_M=meta.block_m, BLOCK_N=meta.block_n,
        num_warps=meta.num_warps,
        num_stages=meta.num_stages,
    )
    return out


def qgemm_act_group_w4packed_from_fp(
    a_fp: torch.Tensor,                 # [M, K] fp16/fp32
    b_w4_packed: torch.Tensor,           # flat uint8 packed row-major [N, K]
    n_out: int,
    k_in: int,
    scale_w: torch.Tensor,              # [N] float OR scalar float
    group_size: int,
    *,
    a_bits: int,
    bias: Optional[torch.Tensor] = None,
    meta: Optional[QGemmMeta] = None,
) -> torch.Tensor:
    """Fused DSTG/per-token-group activation quantization + packed W4 GEMM."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not available. Please `pip install triton` or disable --triton.")

    assert b_w4_packed.dtype == torch.uint8
    assert a_fp.is_cuda and b_w4_packed.is_cuda

    meta = meta or QGemmMeta()
    M, K = a_fp.shape
    N = int(n_out)
    k_in = int(k_in)
    assert K == k_in, (K, k_in)
    if b_w4_packed.numel() < _ceil_div(N * K, 2):
        raise ValueError(f"Packed W4 buffer too small for shape {(N, K)}")

    group_size = int(group_size)
    n_groups = _ceil_div(K, group_size)
    qmin = -(1 << (int(a_bits) - 1))
    qmax = (1 << (int(a_bits) - 1)) - 1

    out = torch.empty((M, N), device=a_fp.device, dtype=meta.out_dtype)
    scale_w = scale_w.to(device=a_fp.device, dtype=torch.float32)
    scale_w_is_scalar = (scale_w.numel() == 1)

    has_bias = bias is not None
    if bias is None:
        bias = torch.empty((1,), device=a_fp.device, dtype=torch.float32)

    grid = (_ceil_div(M, meta.block_m), _ceil_div(N, meta.block_n))

    qgemm_act_group_w4packed_fp_kernel[grid](
        a_fp, b_w4_packed, out,
        M, N, K,
        a_fp.stride(0), a_fp.stride(1),
        out.stride(0), out.stride(1),
        scale_w,
        bias,
        SCALE_W_IS_SCALAR=scale_w_is_scalar,
        HAS_BIAS=has_bias,
        OUT_FP16=(meta.out_dtype == torch.float16),
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        BLOCK_K=meta.block_k,
        QMIN=qmin,
        QMAX=qmax,
        BLOCK_M=meta.block_m, BLOCK_N=meta.block_n,
        num_warps=meta.num_warps,
        num_stages=meta.num_stages,
    )
    return out
