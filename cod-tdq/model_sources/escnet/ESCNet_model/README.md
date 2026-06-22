# ESCNet Upstream Subtree / ESCNet 上游子树

## 中文

本目录保留 ESCNet 模型工程。当前 COD_TDQ 仓库中推荐：

```bash
python -m pip install -r requirements.txt
```

该 requirements 写明 `torch==2.6.0`、`torchvision==0.21.0`、
`torchaudio==2.6.0`。实际 CUDA/PyTorch 组合需要按本机环境确认。

量化入口不在本目录；请使用：

- `scripts/export/export_escnet_quant.sh`
- `quantization/escnet/scripts/run_infer_quant.sh`
- `docs/QUICK_START.md`

## English

This directory keeps the ESCNet source subtree. Its requirements currently pin
`torch==2.6.0`, `torchvision==0.21.0` and `torchaudio==2.6.0`; verify the
CUDA/PyTorch combination locally. Use the COD_TDQ wrappers for quantization and
inference.
