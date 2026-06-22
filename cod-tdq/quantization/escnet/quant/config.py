from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Literal, Optional

ActQuantMode = Literal[
    "per_tensor",          # static (calibrated) symmetric per-tensor
    "per_channel",         # static (calibrated) symmetric per-channel (C axis)
    "per_dstg_group",      # dynamic per-DSTG-group
    "per_token_group",     # deprecated alias
]

WeightQuantMode = Literal[
    "per_tensor",          # symmetric per-tensor
    "per_channel",         # symmetric per-output-channel
]


@dataclass
class QuantConfig:
    """Quantization configuration for QDQ PTQ.

    Notes
    -----
    * W4 is stored in int8 buffers (range [-8, 7]) for simplicity.
    * "per_dstg_group" activation quant is **dynamic** (computed on-the-fly).
    """

    # bitwidths
    w_bits: int = 8
    a_bits: int = 8

    # weight quant
    w_mode: WeightQuantMode = "per_channel"

    # activation quant
    a_mode: ActQuantMode = "per_dstg_group"

    # per-DSTG-group settings
    group_size: int = 32
    dstg_group_size: Optional[int] = None
    dstg_clip_percentile: Optional[float] = None  # e.g. 0.99; None -> absmax
    token_clip_percentile: Optional[float] = None  # deprecated alias

    # DCRP joint constraints (only enabled when BOTH provided)
    dcrp_tau: Optional[float] = None
    dcrp_zero_ratio: Optional[float] = None
    star_tau: Optional[float] = None  # deprecated alias
    star_zero_ratio: Optional[float] = None  # deprecated alias

    # Optional residual correction (EP-style). 0/None disables.
    ep_residual_topk: int = 0

    # Calibration for static modes
    calib_batches: int = 32
    calib_batch_size: int = 4

    # Module selection
    exclude_name_regex: Optional[str] = None  # python regex over module full names

    # Misc
    verbose: bool = False

    def _normalize_aliases(self) -> None:
        mode = str(self.a_mode).lower().strip()
        if mode in ("per_token_group", "tokengroup", "token_group", "tgq", "dstg"):
            self.a_mode = "per_dstg_group"

        if self.dstg_group_size is not None:
            self.group_size = int(self.dstg_group_size)
        self.dstg_group_size = int(self.group_size)

        if self.dstg_clip_percentile is None and self.token_clip_percentile is not None:
            self.dstg_clip_percentile = self.token_clip_percentile
        if self.token_clip_percentile is None and self.dstg_clip_percentile is not None:
            self.token_clip_percentile = self.dstg_clip_percentile

        if self.dcrp_tau is None and self.star_tau is not None:
            self.dcrp_tau = self.star_tau
        if self.dcrp_zero_ratio is None and self.star_zero_ratio is not None:
            self.dcrp_zero_ratio = self.star_zero_ratio
        if self.star_tau is None and self.dcrp_tau is not None:
            self.star_tau = self.dcrp_tau
        if self.star_zero_ratio is None and self.dcrp_zero_ratio is not None:
            self.star_zero_ratio = self.dcrp_zero_ratio

    def __post_init__(self) -> None:
        self._normalize_aliases()
        if self.w_bits not in (2, 3, 4, 8):
            raise ValueError(f"Unsupported w_bits={self.w_bits}")
        if self.a_bits not in (2, 3, 4, 8):
            raise ValueError(f"Unsupported a_bits={self.a_bits}")
        if self.a_mode == "per_dstg_group" and self.group_size <= 0:
            raise ValueError("group_size must be >0 for per_dstg_group")

    @property
    def w_qmax(self) -> int:
        return (1 << (self.w_bits - 1)) - 1

    @property
    def a_qmax(self) -> int:
        return (1 << (self.a_bits - 1)) - 1

    def to_dict(self) -> Dict[str, Any]:
        self._normalize_aliases()
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "QuantConfig":
        src = dict(d or {})
        if "token_clip_percentile" in src and "dstg_clip_percentile" not in src:
            src["dstg_clip_percentile"] = src["token_clip_percentile"]
        if "star_tau" in src and "dcrp_tau" not in src:
            src["dcrp_tau"] = src["star_tau"]
        if "star_zero_ratio" in src and "dcrp_zero_ratio" not in src:
            src["dcrp_zero_ratio"] = src["star_zero_ratio"]
        if "dstg_group_size" in src and "group_size" not in src:
            src["group_size"] = src["dstg_group_size"]
        cfg = cls(**src)
        cfg._normalize_aliases()
        return cfg
