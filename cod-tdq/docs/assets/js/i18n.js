(() => {
  'use strict';
  const params = new URLSearchParams(window.location.search);
  if (params.get('lang') !== 'zh') return;

  const zh = new Map(Object.entries({
    'Skip to content': '跳转到正文',
    'Failure': '失效机制', 'Method': '方法', 'Evidence': '诊断证据', 'Results': '实验结果', 'Deployment': '部署', 'Citation': '引用',
    'Read paper': '阅读论文', 'Open navigation': '打开导航', 'Close navigation': '关闭导航', 'English': 'English',
    'Post-training W4A4 for camouflaged object detection': '面向伪装目标检测的训练后 W4A4 量化',
    'When W4A4 Breaks Camouflaged Object Detection': '当 W4A4 破坏伪装目标检测',
    'Token-Group Dual-Constraint Activation Quantization': 'Token 组双约束激活量化',
    '4-bit weights are not the breaking point.': '真正的断点不在 4-bit 权重。',
    '4-bit activations are.': '而在 4-bit 激活。',
    'COD-TDQ isolates the token-local failure and preserves the weak boundary evidence that camouflage detectors need.': 'COD-TDQ 定位 token 局部失效，并保留伪装目标检测依赖的微弱边界证据。',
    'Nankai University': '南开大学', 'Tianjin University of Technology': '天津理工大学',
    'AAIS, Nankai University': '南开大学交叉科学中心', 'Nankai International Advanced Research Institute, Shenzhen Futian': '南开大学深圳福田国际先进研究院',
    'Paper': '论文', 'Code': '代码', 'Dataset': '数据集', 'Weights': '模型权重',
    'THE W4A4 CLIFF': 'W4A4 性能断崖', 'shared range': '共享范围', 'boundary → 0': '边界 → 0', 'token-group ranges': 'token 组范围', 'boundary retained': '保留边界',
    'Naive W4A4': '朴素 W4A4',
    'The mask does not merely soften—it nearly disappears. COD-TDQ restores the signal without retraining.': '掩码并非轻微退化，而是近乎消失。COD-TDQ 无需重训练即可恢复信号。',
    'zeroed boundary activations': '被置零的边界激活', 'Sα over strongest CFRN W4A4 baselines': '相对最强 CFRN W4A4 基线的 Sα 提升',
    'measured throughput vs. FP32': '实测吞吐量相对 FP32', 'CFRN deployment artifact': 'CFRN 部署产物大小',
    '01 / THE FAILURE': '01 / 失效定位', 'W4A4 is not a gentle degradation.': 'W4A4 并非温和退化。',
    'Holding 8-bit activations nearly preserves FP32 accuracy. Moving activations to 4 bits causes a task-specific cliff.': '保持 8-bit 激活时，精度几乎与 FP32 一致；当激活降至 4 bit，COD 出现任务特有的性能断崖。',
    'Paper Table 1': '论文表 1', 'baseline': '基线', 'naive PTQ': '朴素 PTQ', '4-bit weights': '4-bit 权重', '4-bit activations': '4-bit 激活',
    'Weights can go to 4 bits while the mask survives. The cliff appears when': '权重降至 4 bit 时掩码仍能保留，真正的断崖出现在', 'activations': '激活',
    'Across all four CFRN datasets, naive W4A8 averages': '在 CFRN 的四个数据集上，朴素 W4A8 的平均', 'close to FP32 at': '接近 FP32 的', 'Naive W4A4 falls to': '而朴素 W4A4 跌至', 'This isolates activation precision as the dominant failure factor.': '这说明激活精度是主导失效因素。',
    'WHY DOES W4A4 BREAK COD?': '为什么 W4A4 会破坏 COD？', 'A shared range silences the signal COD needs most.': '共享范围让 COD 最需要的信号归零。',
    'Follow the failure from a background spike to a missing boundary.': '从一个背景尖峰出发，追踪边界如何一步步消失。',
    'background spike': '背景尖峰', 'Heavy-tailed background': '重尾背景激活', 'A few background tokens carry extreme activation spikes.': '少量背景 token 出现极端激活尖峰。',
    'one range for all': '所有 token 共用范围', 'Shared-range domination': '共享范围支配', 'The outlier dictates one clipping radius': '极端值为每个 token 决定同一个截断半径', 'for every token.': '。',
    'only 15 signed levels': '仅 15 个有符号量化级', 'Coarse 4-bit step': '4-bit 步长变粗', 'The wider range inflates Δ = c / 7 for every token.': '更宽的范围使每个 token 的 Δ = c / 7 增大。',
    'boundary evidence lost': '边界证据丢失', 'Boundary falls to zero': '边界落入零桶', 'Responses inside |x| ≤ Δ/2 are rounded to exactly zero.': '满足 |x| ≤ Δ/2 的响应被舍入为零。',
    'Expand figure': '放大图片', 'Figure 1.': '图 1。',
    'On CFRN/NC4K, naive W4A4 widens the normalized clipping range, inflates Δ, and raises zero-bin mass ρ0; the target mask collapses with it.': '在 CFRN/NC4K 上，朴素 W4A4 扩大归一化截断范围、增大 Δ 并提高零桶质量 ρ0，目标掩码随之坍塌。',
    'THREE DIAGNOSTICS': '三个诊断量', 'Global clip radius normalized by tensor dispersion. Larger means a wider-than-typical range.': '按张量离散度归一化的全局截断半径；越大表示范围相对典型值越宽。',
    'Quantization step relative to local signal dispersion. Larger means locally coarser resolution.': '量化步长相对局部信号离散度的比例；越大表示局部分辨率越粗。', 'Fraction of selected activations rounded to exactly zero.': '被舍入为零的选定激活比例。',
    '02 / COD-TDQ': '02 / COD-TDQ 方法', 'Localize the range. Then constrain it.': '先局部化范围，再约束范围。',
    'COD-TDQ is a purely post-training, token-local activation quantizer. Its two components solve different parts of the same collapse loop—and only their combination consistently restores COD masks.': 'COD-TDQ 是纯训练后、token 局部的激活量化器。两个组件分别处理坍塌链条中的不同环节，组合后才能稳定恢复 COD 掩码。',
    'SHARED RANGE': '共享范围', 'one background token sets Δ for all': '一个背景 token 决定所有 token 的 Δ', 'Direct-Sum Token-Group': '直和 Token 组', 'Dual-Constraint Range Projection': '双约束范围投影', 'weak structure remains signed': '保留微弱结构的符号信息',
    'REMOVE CROSS-TOKEN COUPLING': '解除跨 TOKEN 耦合', 'Direct-Sum Token-Group Decomposition': '直和 Token 组分解',
    'DSTG partitions each token vector into fixed-size channel groups and gives every group its own activation range. A heavy-tailed background group can no longer dictate the resolution used by unrelated boundary groups.': 'DSTG 将每个 token 向量划分为固定大小的通道组，并为每组分配独立激活范围。重尾背景组不再能够支配无关边界组的量化分辨率。',
    'group size g = 32 in all reported experiments': '所有报告实验均使用组大小 g = 32', 'KEEP EACH GROUP STABLE': '保持每组稳定',
    'Dual-Constraint Range Projection': '双约束范围投影', 'DSTG removes interference between groups, but a single group can still be heavy-tailed. DCRP projects its clipping radius against two explicit stability bounds.': 'DSTG 消除了组间干扰，但单个组仍可能呈重尾分布。DCRP 根据两个显式稳定性界投影其截断半径。',
    'Bound step size relative to group dispersion.': '约束步长相对组内离散度的比例。', 'Bound the fraction that collapses into zero.': '约束落入零桶的激活比例。',
    'Method overview.': '方法概览。', 'COD-TDQ applies token-group range selection before uniform signed W4A4 quantization. The projection uses one shared setting across datasets and both backbones: g = 32, τ = 1.0, zr = 0.2.': 'COD-TDQ 在有符号均匀 W4A4 量化前执行 token 组范围选择。所有数据集和两个骨干网络共用同一设置：g = 32、τ = 1.0、zr = 0.2。',
    '03 / MECHANISM EVIDENCE': '03 / 机制证据', 'The diagnostics move in the predicted direction.': '诊断量按机制预测的方向变化。',
    'Two paper figures test the mechanism directly: DSTG reduces scale interference and boundary zeroing; DCRP reduces violations of both stability bounds.': '两张论文图直接验证机制：DSTG 降低尺度干扰与边界置零，DCRP 减少对两个稳定性界的违反。',
    'DSTG / RANGE INTERFERENCE': 'DSTG / 范围干扰', 'DCRP / CONSTRAINT VIOLATIONS': 'DCRP / 约束违反',
    'Token-group scaling suppresses background-driven range inflation. The fraction of zeroed boundary activations falls from': 'token 组缩放抑制背景驱动的范围膨胀。被置零的边界激活比例从', 'under naive W4A4 to': '（朴素 W4A4）降至', 'with COD-TDQ.': '（COD-TDQ）。',
    'Groups exceeding C1 drop from': '超过 C1 的组从', 'Groups with pre-projection ρ0 above zr drop from': '投影前 ρ0 超过 zr 的组从', 'under COD-TDQ statistics.': '。',
    '04 / QUANTITATIVE RESULTS': '04 / 定量结果', 'Recovery holds across models and datasets.': '精度恢复跨模型、跨数据集成立。',
    "All rows below use the paper's common evaluation pipeline. COD-TDQ and PTQ baselines are W4A4; FP32 is shown as a reference. Sα is higher-better, MAE is lower-better.": '下表均使用论文统一评测流程。COD-TDQ 与 PTQ 基线均为 W4A4，FP32 仅作参考。Sα 越高越好，MAE 越低越好。',
    'Choose backbone results': '选择骨干网络结果', 'Swin-based': '基于 Swin', 'PVT-style': 'PVT 风格', 'Method': '方法', 'reference': '参考', 'strongest Sα baseline': '最强 Sα 基线', 'strong baseline': '强基线',
    'COD-TDQ improves Sα by 11.8–16.1 points over the strongest CFRN W4A4 baseline on each dataset. Full five-metric results and all baselines are in the paper.': '在每个数据集上，COD-TDQ 相对最强 CFRN W4A4 基线将 Sα 提高 11.8–16.1 个百分点。完整五指标结果及全部基线见论文。',
    'COD-TDQ restores ESCNet to near-FP32 W4A4 accuracy on all four benchmarks; numbers are reported at full precision in supplementary Table S2.': 'COD-TDQ 在四个基准上将 ESCNet 的 W4A4 精度恢复至接近 FP32；完整精度数值见补充材料表 S2。',
    'COMPONENT CHECK · NC4K': '组件验证 · NC4K', 'Neither component tells the whole story alone.': '任一组件单独使用都不完整。', 'DSTG only': '仅 DSTG', 'DCRP only': '仅 DCRP',
    'On CFRN, local ranges alone remain vulnerable to heavy tails inside each group; projection alone cannot remove cross-token coupling everywhere. Together they recover the mask.': '在 CFRN 上，仅局部范围仍受组内重尾影响；仅投影也无法全面解除跨 token 耦合。二者结合才能恢复掩码。',
    '05 / QUALITATIVE RESULTS': '05 / 定性结果', 'What the numbers mean: the object comes back.': '数字背后的含义：目标重新出现。',
    'Weak contours, textured backgrounds, and low-contrast regions expose the failure most clearly. COD-TDQ tracks FP32 structure where naive W4A4 becomes fragmented or nearly blank.': '弱轮廓、纹理背景与低对比区域最能暴露失效。朴素 W4A4 输出碎片化甚至近乎空白时，COD-TDQ 仍能跟随 FP32 结构。',
    'MAIN PAPER QUALITATIVE': '主文定性对比', 'Inspect masks': '查看掩码', 'Each example uses two rows for CFRN and ESCNet. COD-TDQ retains thin structure and complete foreground regions; naive W4A4 frequently produces sparse fragments.': '每个案例分别展示 CFRN 与 ESCNet 两行结果。COD-TDQ 保留细薄结构和完整前景，而朴素 W4A4 常产生稀疏碎片。',
    '06 / MEASURED DEPLOYMENT': '06 / 实测部署', 'Accuracy recovery does not erase the low-bit gain.': '恢复精度并未牺牲低比特收益。',
    'The paper benchmarks end-to-end CFRN inference on one NVIDIA RTX 4090 at 384 × 384, batch size 4, using the released Triton-based quantized path.': '论文在单张 NVIDIA RTX 4090 上，以 384 × 384 输入、batch size 4，测试发布的 Triton 量化路径下 CFRN 端到端推理。',
    'input': '输入', 'batch': '批大小', 'Deployment scope': '部署范围说明', 'This is measured software-path performance, not a claim of fully native end-to-end INT4 execution. Packed INT4 weights are dequantized on the fly and supported operators execute in the selected floating compute dtype; the Triton path covers 69.73% of quantized operators.': '这是量化软件路径的实测性能，并非完全原生的端到端 INT4 执行。打包 INT4 权重会在线反量化，受支持算子以选定的浮点计算类型执行；Triton 路径覆盖 69.73% 的量化算子。',
    'THROUGHPUT': '吞吐量', 'images / second': '图像 / 秒', 'vs. FP32': '相对 FP32', 'LATENCY': '时延', 'ms / image': '毫秒 / 图像', 'ARTIFACT': '部署产物', 'PEAK GPU MEMORY': '峰值显存',
    'Weight / artifact ↓': '权重 / 产物 ↓', 'FPS ↑': 'FPS ↑', 'Latency ↓': '时延 ↓', 'Peak memory ↓': '峰值显存 ↓',
    '07 / ABSTRACT': '07 / 摘要', 'The paper, in brief.': '论文概要。', 'Camouflaged object detection depends on evidence that aggressive activation quantization is unusually likely to erase.': '伪装目标检测依赖的细微信号，恰恰最容易被激进激活量化抹除。',
    'COD-TDQ diagnoses a task-specific W4A4 cliff: heavy-tailed background tokens dominate a shared activation range, enlarge the quantization step, and push weak but structured boundary cues into the zero bin. Direct-Sum Token-Group scaling removes cross-token range domination; Dual-Constraint Range Projection bounds the step-to-dispersion ratio and zero-bin mass within each group. Across CAMO, CHAMELEON, COD10K, and NC4K with CFRN and ESCNet, the method improves W4A4 accuracy without retraining.': 'COD-TDQ 诊断出任务特有的 W4A4 性能断崖：重尾背景 token 主导共享激活范围，增大量化步长，并将微弱但结构化的边界线索推入零桶。DSTG 消除跨 token 范围支配，DCRP 约束每组的步长-离散度比与零桶质量。在 CFRN 和 ESCNet 上，COD-TDQ 无需重训练即可提升 CAMO、CHAMELEON、COD10K 与 NC4K 的 W4A4 精度。',
    '08 / CITATION & RESOURCES': '08 / 引用与资源', 'Build on COD-TDQ.': '基于 COD-TDQ 开展研究。', 'Paper, code, datasets, released FP32 and quantized checkpoints, plus Chinese documentation are publicly linked below.': '下方提供论文、代码、数据集、FP32 与量化检查点，以及中文文档。',
    'Paper / arXiv v2': '论文 / arXiv v2', 'Code / GitHub': '代码 / GitHub', 'COD datasets / Hugging Face': 'COD 数据集 / Hugging Face', 'Model weights / Hugging Face': '模型权重 / Hugging Face', 'Chinese documentation': '中文文档', 'Chinese paper PDF': '中文论文 PDF',
    'REPOSITORY BIBTEX': '仓库 BIBTEX', 'Copy': '复制', 'Copied': '已复制', 'Selected': '已选中',
    'VCIP · College of Computer Science · Nankai University': 'VCIP · 南开大学计算机学院', 'Scientific figures © the authors · arXiv:2604.16855': '科研图片版权归论文作者所有 · arXiv:2604.16855',
    'Scroll or pinch to inspect the full-resolution figure.': '滚动或双指缩放以查看完整分辨率图片。'
  }));

  document.documentElement.lang = 'zh-CN';
  document.title = 'COD-TDQ — 当 W4A4 破坏伪装目标检测';
  const replaceText = (node) => {
    const raw = node.nodeValue;
    const trimmed = raw.trim();
    if (!trimmed || !zh.has(trimmed)) return;
    node.nodeValue = raw.replace(trimmed, zh.get(trimmed));
  };
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) replaceText(walker.currentNode);

  const htmlBySelector = {
    '.hero-deck': '真正的断点不在 4-bit 权重，<strong>而在 4-bit 激活。</strong>COD-TDQ 定位 token 局部失效，并保留伪装目标检测依赖的微弱边界证据。',
    '.affiliations': '<sup>1</sup> 南开大学 · <sup>2</sup> 天津理工大学 · <sup>3</sup> A*STAR · <sup>4</sup> 南开大学交叉科学中心 · <sup>5</sup> 南开大学深圳福田国际先进研究院',
    '.cliff-content blockquote': '权重降至 4 bit 时掩码仍能保留，真正的断崖出现在<em>激活</em>。',
    '.cliff-content > p': '在 CFRN 的四个数据集上，朴素 W4A8 的平均 <strong>S<sub>α</sub> 为 0.8776</strong>，接近 FP32 的 <strong>0.8864</strong>；朴素 W4A4 则跌至 <strong>0.4448</strong>。这说明激活精度是主导失效因素。',
    '.evidence-large figcaption': 'token 组缩放抑制背景驱动的范围膨胀。被置零的边界激活比例从朴素 W4A4 的 <strong>41.6%</strong> 降至 COD-TDQ 的 <strong>14.2%</strong>。',
    '.evidence-wide figcaption': '超过 C1 的组从 <strong>72.60% 降至 0.00%</strong>；投影前 ρ<sub>0</sub> 超过 zr 的组从朴素 W4A4 的 <strong>98.36%</strong> 降至 COD-TDQ 统计下的 <strong>20.87%</strong>。',
    '.results-intro > p': '下表均使用论文统一评测流程。COD-TDQ 与 PTQ 基线均为 W4A4，FP32 仅作参考。S<sub>α</sub> 越高越好，MAE 越低越好。',
    '.metric-rail article:nth-child(2) span': '相对最强 CFRN W4A4 基线的 S<sub>α</sub> 提升',
    '.deployment-copy > p:not(.section-index)': '论文在单张 NVIDIA RTX 4090 上，以 384 × 384 输入、batch size 4，测试发布的 Triton 量化路径下 CFRN 端到端推理。',
    '.scope-note p': '这是量化软件路径的实测性能，并非完全原生的端到端 INT4 执行。打包 INT4 权重会在线反量化，受支持算子以选定的浮点计算类型执行；Triton 路径覆盖 69.73% 的量化算子。',
    '.abstract-layout > div:last-child > p:last-child': 'COD-TDQ 诊断出任务特有的 W4A4 性能断崖：重尾背景 token 主导共享激活范围，增大量化步长，并将微弱但结构化的边界线索推入零桶。DSTG 消除跨 token 范围支配，DCRP 约束每组的步长-离散度比与零桶质量。在 CFRN 和 ESCNet 上，COD-TDQ 无需重训练即可提升 CAMO、CHAMELEON、COD10K 与 NC4K 的 W4A4 精度。'
  };
  Object.entries(htmlBySelector).forEach(([selector, html]) => {
    const element = document.querySelector(selector);
    if (element) element.innerHTML = html;
  });

  const textBySelector = {
    '.paper-title': '当 W4A4 破坏伪装目标检测',
    '.paper-subtitle': 'Token 组双约束激活量化',
    '.visual-caption': '掩码并非轻微退化，而是近乎消失。COD-TDQ 无需重训练即可恢复信号。',
    '.cliff-section .section-lead': '保持 8-bit 激活时，精度几乎与 FP32 一致；当激活降至 4 bit，COD 出现任务特有的性能断崖。',
    '.centered-heading > p:last-child': '从一个背景尖峰出发，追踪边界如何一步步消失。',
    '.method-intro > p': 'COD-TDQ 是纯训练后、token 局部的激活量化器。两个组件分别处理坍塌链条中的不同环节，组合后才能稳定恢复 COD 掩码。',
    '.evidence-intro > p': '两张论文图直接验证机制：DSTG 降低尺度干扰与边界置零，DCRP 减少对两个稳定性界的违反。',
    '.qualitative-intro > p': '弱轮廓、纹理背景与低对比区域最能暴露失效。朴素 W4A4 输出碎片化甚至近乎空白时，COD-TDQ 仍能跟随 FP32 结构。',
    '.citation-layout .section-heading > p:last-of-type': '下方提供论文、代码、数据集、FP32 与量化检查点，以及中文文档。'
  };
  Object.entries(textBySelector).forEach(([selector, value]) => {
    const element = document.querySelector(selector);
    if (element) element.textContent = value;
  });

  document.querySelectorAll('[data-language]').forEach((link) => {
    if (link.dataset.language === 'zh') link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
})();
