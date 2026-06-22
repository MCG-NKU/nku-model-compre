# CFRN COD-TDQ

This directory contains the CFRN/CFRNet COD-TDQ implementation.

```text
quantization/cfrn/
├── quantlib/
│   ├── builder.py
│   ├── calib.py
│   ├── config.py
│   ├── qmodules.py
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
