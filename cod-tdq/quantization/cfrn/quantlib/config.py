from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


_ACT_MODE_ALIASES = {
    "per_token_group": "per_dstg_group",
    "tokengroup": "per_dstg_group",
    "token_group": "per_dstg_group",
    "tgq": "per_dstg_group",
    "dstg": "per_dstg_group",
    "per_dstg_group": "per_dstg_group",
}


@dataclass
class QuantConfig:
    w_bits: int = 4
    a_bits: int = 4

    w_per_channel: bool = True
    w_group_size: Optional[int] = None
    w_clip_percentile: Optional[float] = None

    a_per_channel: bool = False
    a_clip_percentile: Optional[float] = None

    method: str = "cod_tdq"
    act_mode: str = "per_dstg_group"
    act_group_size: int = 32
    dstg_group_size: Optional[int] = 32
    dstg_clip_percentile: Optional[float] = None

    # Backward-compatible aliases used by early checkpoints.
    token_clip_percentile: Optional[float] = None
    token_step_over_std: Optional[float] = None
    token_zero_ratio: Optional[float] = None

    dcrp_tau: Optional[float] = None
    dcrp_zero_ratio: Optional[float] = None

    token_outlier_bypass: bool = False
    token_outlier_topk: int = 0

    quant_conv: bool = True
    quant_linear: bool = True
    skip_patterns: Optional[List[str]] = None

    compute_dtype: str = "fp16"
    calib_num: int = 128
    calib_seed: int = 3407

    # Kept as inert compatibility fields for older scripts/checkpoints.
    act_channel_perm: bool = False
    outlier_channel_ratio: float = 0.0
    softmax_quant: bool = False

    def _normalize_act_mode(self) -> None:
        mode = str(self.act_mode).strip().lower()
        self.act_mode = _ACT_MODE_ALIASES.get(mode, mode)

    def normalize_dstg_dcrp(self) -> None:
        self._normalize_act_mode()

        if self.dstg_group_size is not None:
            self.act_group_size = int(self.dstg_group_size)
        self.dstg_group_size = int(self.act_group_size)

        if self.dstg_clip_percentile is None and self.token_clip_percentile is not None:
            self.dstg_clip_percentile = self.token_clip_percentile
        if self.token_clip_percentile is None and self.dstg_clip_percentile is not None:
            self.token_clip_percentile = self.dstg_clip_percentile

        if self.dcrp_tau is None and self.token_step_over_std is not None:
            self.dcrp_tau = self.token_step_over_std
        if self.dcrp_zero_ratio is None and self.token_zero_ratio is not None:
            self.dcrp_zero_ratio = self.token_zero_ratio
        if self.token_step_over_std is None and self.dcrp_tau is not None:
            self.token_step_over_std = self.dcrp_tau
        if self.token_zero_ratio is None and self.dcrp_zero_ratio is not None:
            self.token_zero_ratio = self.dcrp_zero_ratio

    def to_dict(self) -> Dict[str, Any]:
        self.normalize_dstg_dcrp()
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "QuantConfig":
        cfg = QuantConfig()
        src = dict(data or {})
        if "dstg_group_size" in src and "act_group_size" not in src:
            src["act_group_size"] = src["dstg_group_size"]
        if "token_clip_percentile" in src and "dstg_clip_percentile" not in src:
            src["dstg_clip_percentile"] = src["token_clip_percentile"]
        if "token_step_over_std" in src and "dcrp_tau" not in src:
            src["dcrp_tau"] = src["token_step_over_std"]
        if "token_zero_ratio" in src and "dcrp_zero_ratio" not in src:
            src["dcrp_zero_ratio"] = src["token_zero_ratio"]

        for key, value in src.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        cfg.normalize_dstg_dcrp()
        return cfg
