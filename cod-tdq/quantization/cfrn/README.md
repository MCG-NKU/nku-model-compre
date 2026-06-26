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

After rebuilding a CFRN quantized checkpoint, call `convert_to_triton_accel` and
`prepare_real_quant_buffers_for_inference` from `quantlib.triton_qmodules`.
Install Triton separately with `python -m pip install triton`.

The corresponding recovered runtime table is documented in
`docs/RECOVERED_CFRN_RUNTIME_TABLE.md`.
