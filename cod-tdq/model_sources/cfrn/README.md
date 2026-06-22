# CFRN Model Source / CFRN 模型源码

## 中文

```text
model_sources/cfrn/
├── config.py
├── lib/
├── models/
├── ifa/
├── utils/
└── legacy/
```

职责：

- `lib/`：CFRNet 网络和 Swin backbone。
- `models/`：较新的构建辅助和 transformer 组件。
- `ifa/`：CFRN 依赖的 IFA 辅助模块。
- `utils/`：数据 loader、训练和评估辅助。
- `legacy/`：原始训练/测试脚本。

用户入口使用 `scripts/`、`quantization/cfrn/` 或 `quantization_models/cfrn/`。

## English

This directory contains the CFRN/CFRNet model source. Use `scripts/`,
`quantization/cfrn/` or `quantization_models/cfrn/` for workflows; do not add
new experiment launchers here.
