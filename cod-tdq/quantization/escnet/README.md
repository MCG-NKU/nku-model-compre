# ESCNet COD-TDQ

This directory contains the ESCNet COD-TDQ implementation.

```text
quantization/escnet/
├── data/
├── methods/
├── quant/
├── scripts/
└── utils/
```

The only exported method registry entry is `ptq_qdq`, which wraps Conv2d/Linear layers with COD-TDQ QDQ modules.

Use the top-level wrappers:

```bash
bash scripts/run_quant.sh --backbone escnet --mode w4a4
bash scripts/run_infer.sh --backbone escnet
```

Large datasets and checkpoints should be placed under `assets/`; they are not committed.
