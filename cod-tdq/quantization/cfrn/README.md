# CFRN COD-TDQ

This directory contains the CFRN/CFRNet COD-TDQ implementation.

```text
quantization/cfrn/
├── quantlib/
│   ├── builder.py
│   ├── calib.py
│   ├── config.py
│   ├── qmodules.py
│   ├── triton_kernels.py
│   ├── triton_qmodules.py
│   └── quant_utils.py
└── tools/
    ├── quantize_cfrn.py
    ├── infer_cfrn.py
    └── eval_cod_metrics.py
```

Use the top-level wrappers:

```bash
bash scripts/run_quant.sh --backbone cfrn --mode w4a4
bash scripts/run_infer.sh --backbone cfrn
```

Large datasets and checkpoints should be placed under `assets/`; they are not committed.

## Real-Quantized Triton Path

The public CFRN release includes only the real-quantized Triton operators needed
by the W4A4 inference path:

- `quantlib/triton_kernels.py`: integer GEMM kernels for quantized CFRN linear
  layers and supported 1x1 convolutions.
- `quantlib/triton_qmodules.py`: module replacement wrappers and buffer
  preparation helpers.

Install Triton separately with `python -m pip install triton`, then enable the
CFRN real-quantized path with:

```bash
CFRN_QUANT_CKPT=assets/quantized_models/cfrn/our.pth \
COD_TEST_ROOT=assets/datasets/cod/TestDataset/CHAMELEON \
PRED_DIR=artifacts/preds/cfrn_codtdq_triton_CHAMELEON \
bash scripts/run_infer.sh --backbone cfrn --triton
```

The script rebuilds the quantized CFRN checkpoint, calls
`convert_to_triton_accel`, and prepares fp32 scale/bias buffers through
`prepare_real_quant_buffers_for_inference`.
