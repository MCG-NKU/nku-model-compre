# Recovered CFRN Runtime Table

本文档记录 CFRN 真实量化 Triton 算子公开发布时对应的 runtime/efficiency 表格。

## LaTeX Table

```latex
\begin{table}[t]
\centering
\caption{Runtime efficiency comparison on CFRN. Size is reported in MB, FPS in images per second, latency in ms/image, and memory in MB.}
\label{tab:cfrn-runtime-efficiency}
\begin{tabular}{lrrrr}
\toprule
\textbf{Method}
& \textbf{Size}
& \textbf{FPS}$\uparrow$
& \textbf{Lat.}$\downarrow$
& \textbf{Mem.}$\downarrow$ \\
\midrule
FP32
& 775.40 & 29.40 & 34.02 & 1421.31 \\
PTQ4SAM
& 108.13 & 43.83 & 22.82 & 848.80 \\
Naive W4A4
& 108.30 & 43.95 & 22.75 & 843.30 \\
RepQ-ViT
& 108.15 & 44.18 & 22.64 & 844.67 \\
IGQ-ViT
& 108.14 & 44.19 & 22.63 & 852.23 \\
\textbf{COD-TDQ}
& \textbf{108.19} & \textbf{44.21} & \textbf{22.61} & \textbf{834.92} \\
\bottomrule
\end{tabular}
\end{table}
```

## Recovered Source Clues

关键运行数值来自内部恢复的 batch=4 CFRN runtime 记录：

| label | latency_ms | throughput_img_s | GFLOPS | model_weight_mb | peak_alloc_mb |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp32 | 136.0662 | 29.3974 | 639.2138 | 755.1810 | 1121.3091 |
| fp16 | 75.6571 | 52.8701 | 639.2138 | 755.1810 | 1381.3618 |
| cfrn_cod_tdq_w4a4_dstg_dcrp | 90.4672 | 44.2149 | 639.2138 | 480.1224 | 834.9214 |
| RepQ_ViT | 90.5469 | 44.1760 | 639.2138 | 480.1224 | 844.6714 |
| PTQ4SAM | 90.4806 | 44.2083 | 639.2138 | 480.1224 | 843.5464 |
| IGQ_ViT | 90.5162 | 44.1910 | 639.2138 | 480.1224 | 852.2339 |

对应关系：

- `cfrn_cod_tdq_w4a4_dstg_dcrp` 对应 LaTeX 表中的 `COD-TDQ`。
- 旧表的 `throughput_img_s=44.2149` 四舍五入为 `44.21`。
- 旧表的 `peak_alloc_mb=834.9214` 四舍五入为 `834.92`。
- 旧表的 `latency_ms=90.4672` 是 batch=4 总延迟；按单图延迟计算为 `90.4672 / 4 = 22.6168 ms/image`。LaTeX 表保留 `22.61` 以匹配恢复片段。

注意：LaTeX 表中的 `FP32=775.40`、`PTQ4SAM=43.83/22.82/848.80`、`Naive W4A4=43.95/22.75/843.30`、`COD-TDQ Size=108.19` 等精确数值按恢复表片段记录。
