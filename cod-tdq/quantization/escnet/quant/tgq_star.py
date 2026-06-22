"""Compatibility shim.

Deprecated file name `tgq_star.py` is kept to avoid breaking old imports.
The canonical implementation now lives in `dstg_dcrp.py`.
"""

from .dstg_dcrp import (  # noqa: F401
    _apply_dcrp_constraints,
    _apply_star_constraints,
    _dstg_clip_value,
    _keep_topk_by_abs,
    _kthvalue_quantile,
    _pad_last_dim,
    _token_clip_value,
    dstg_dcrp_qdq,
    tgq_star_qdq,
)
