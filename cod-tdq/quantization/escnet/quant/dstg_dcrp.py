from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


# Migrated from user's core implementation. Semantics are kept intact.

def _pad_last_dim(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, int]:
    """Pad last dim to be divisible by `multiple`, return (padded, original_C)."""
    C = x.shape[-1]
    if multiple <= 0 or C % multiple == 0:
        return x, C
    pad = multiple - (C % multiple)
    return F.pad(x, (0, pad)), C


def _kthvalue_quantile(x: torch.Tensor, percentile: float, dim: int, keepdim: bool = True) -> torch.Tensor:
    """
    IMPORTANT: keep original semantics: k = ceil(p*n), kthvalue uses 1-indexed k.
    For group_size=32, p=0.99 -> k=32 -> max (effectively no clip).
    """
    p = float(percentile)
    if p >= 1.0:
        return x.amax(dim=dim, keepdim=keepdim)
    if p <= 0.0:
        return x.amin(dim=dim, keepdim=keepdim)
    n = x.shape[dim]
    k = int(math.ceil(p * n))
    k = max(1, min(n, k))
    return torch.kthvalue(x, k=k, dim=dim, keepdim=keepdim).values


def _dstg_clip_value(x: torch.Tensor, dstg_clip_percentile: Optional[float], dim: int = -1) -> torch.Tensor:
    """
    DSTG clip:
      - default: max(|x|)
      - optional: kthvalue percentile on |x|
    """
    abs_x = x.abs()
    if dstg_clip_percentile is None:
        clip = abs_x.amax(dim=dim, keepdim=True)
    else:
        clip = _kthvalue_quantile(abs_x, float(dstg_clip_percentile), dim=dim, keepdim=True)
    return torch.clamp(clip, min=1e-8)


def _apply_dcrp_constraints(
    clip: torch.Tensor,
    x: torch.Tensor,
    qmax: int,
    tau: Optional[float],
    zero_ratio: Optional[float],
    dim: int = -1,
) -> torch.Tensor:
    """
    DCRP = joint constraint (do not split):
      - tau: step/std <= tau  => clip <= qmax * tau * std
      - zero_ratio: approx P(q=0) <= zr => clip <= 2*qmax*Q_zr(|x|)
    Only enabled when tau and zero_ratio are both set.
    """
    if tau is None or zero_ratio is None:
        return torch.clamp(clip, min=1e-8)

    std = x.float().std(dim=dim, keepdim=True, unbiased=False) + 1e-12
    c_tau = float(qmax) * float(tau) * std.to(clip.dtype)

    zr = float(zero_ratio)
    zr = max(0.0, min(1.0, zr))
    thr = _kthvalue_quantile(x.abs(), zr, dim=dim, keepdim=True)
    c_zr = 2.0 * float(qmax) * thr.to(clip.dtype)

    out = torch.minimum(clip, c_tau)
    out = torch.minimum(out, c_zr)
    return torch.clamp(out, min=1e-8)


def _keep_topk_by_abs(res: torch.Tensor, k: int, dim: int = -1) -> torch.Tensor:
    """
    EP residual topk:
      - k<=0: keep all
      - k>0: only keep top-k by |res| along `dim`
    """
    if k is None or int(k) <= 0:
        return res
    k = int(k)
    n = res.shape[dim]
    if k >= n:
        return res
    idx = res.abs().topk(k=k, dim=dim, largest=True).indices
    out = torch.zeros_like(res)
    out.scatter_(dim, idx, res.gather(dim, idx))
    return out


def dstg_dcrp_qdq(
    x: torch.Tensor,
    *,
    qmax: int,
    group_size: int,
    dstg_clip_percentile: Optional[float],
    tau: Optional[float],
    zero_ratio: Optional[float],
    residual_topk: int = 0,
) -> torch.Tensor:
    """Per-DSTG-group QDQ with optional DCRP joint constraints."""
    orig_dtype = x.dtype

    # Work in fp32 for stable stats/rounding, then cast back.
    xf = x.float()

    # Support both [B, N, C] and [B, C, H, W]
    if xf.dim() == 3:
        # [B, N, C]
        padded, C0 = _pad_last_dim(xf, group_size)
        B, N, C = padded.shape
        G = C // group_size
        xg = padded.view(B, N, G, group_size)
        clip = _dstg_clip_value(xg, dstg_clip_percentile, dim=-1)
        clip = _apply_dcrp_constraints(clip, xg, qmax=qmax, tau=tau, zero_ratio=zero_ratio, dim=-1)
        scale = clip / float(qmax)
        q = torch.round(xg / scale).clamp(-qmax, qmax)
        deq = q * scale
        res = xg - deq
        res = _keep_topk_by_abs(res, residual_topk, dim=-1)
        y = deq + res
        y = y.view(B, N, C)
        y = y[..., :C0]
        return y.to(orig_dtype)

    if xf.dim() == 4:
        # [B, C, H, W] -> treat each spatial location as a token
        B, C, H, W = xf.shape
        tokens = xf.permute(0, 2, 3, 1).reshape(B, H * W, C)  # [B, N, C]
        y = dstg_dcrp_qdq(
            tokens,
            qmax=qmax,
            group_size=group_size,
            dstg_clip_percentile=dstg_clip_percentile,
            tau=tau,
            zero_ratio=zero_ratio,
            residual_topk=residual_topk,
        )
        y = y.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return y.to(orig_dtype)

    # Fallback: treat as per-tensor
    clip = xf.abs().amax().clamp(min=1e-8)
    scale = clip / float(qmax)
    q = torch.round(xf / scale).clamp(-qmax, qmax)
    return (q * scale).to(orig_dtype)


# ---------------------------------------------------------------------------
# Backward compatibility aliases
# ---------------------------------------------------------------------------

def _token_clip_value(x: torch.Tensor, token_clip_percentile: Optional[float], dim: int = -1) -> torch.Tensor:
    return _dstg_clip_value(x, token_clip_percentile, dim=dim)


def _apply_star_constraints(
    clip: torch.Tensor,
    x: torch.Tensor,
    qmax: int,
    tau: Optional[float],
    zero_ratio: Optional[float],
    dim: int = -1,
) -> torch.Tensor:
    return _apply_dcrp_constraints(clip=clip, x=x, qmax=qmax, tau=tau, zero_ratio=zero_ratio, dim=dim)


def tgq_star_qdq(
    x: torch.Tensor,
    *,
    qmax: int,
    group_size: int,
    token_clip_percentile: Optional[float],
    tau: Optional[float],
    zero_ratio: Optional[float],
    residual_topk: int = 0,
) -> torch.Tensor:
    return dstg_dcrp_qdq(
        x,
        qmax=qmax,
        group_size=group_size,
        dstg_clip_percentile=token_clip_percentile,
        tau=tau,
        zero_ratio=zero_ratio,
        residual_topk=residual_topk,
    )
