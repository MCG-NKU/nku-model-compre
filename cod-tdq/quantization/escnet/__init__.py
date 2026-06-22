"""ESCNet PTQ/QDQ quantization toolkit.

Drop-in package: imports ESCNet from your repo and wraps Conv/Linear modules with
quantized QDQ layers (W8A8/W4A8/W4A4), including per-DSTG-group + DCRP.

Nothing in your original ESCNet code needs to be modified.
"""

from .quant.config import QuantConfig  # noqa: F401
