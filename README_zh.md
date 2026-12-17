<p align="center">
  <img src="assets/banner.svg" width="100%" alt="SPKD">
</p>

<div align="center">

<h1>Lock the Start, Soften the Rest<br>Split-Position Knowledge Distillation<br>for Input-Free Continual Learning</h1>

<p><strong>Chinese Academy of Sciences</strong> &nbsp; &middot; &nbsp; <strong>University of Chinese Academy of Sciences</strong></p>

<p><a href="README.md">English</a> &nbsp; / &nbsp; <strong>简体中文</strong></p>

<p>
  <a href="https://arxiv.org/abs/2612.14931"><img alt="arXiv 2612.14931" src="https://img.shields.io/badge/arXiv-2612.14931-B52336?style=flat-square"></a>
  <a href="https://arxiv.org/pdf/2612.14931"><img alt="Paper PDF" src="https://img.shields.io/badge/Paper-PDF-8A1727?style=flat-square"></a>
  <a href="docs/reproduction.md"><img alt="Reproduction guide" src="https://img.shields.io/badge/Guide-Reproduction-334155?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-374151?style=flat-square"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-334155?style=flat-square">
  <img alt="PyTorch 2.9" src="https://img.shields.io/badge/PyTorch-2.9-334155?style=flat-square">
</p>

<p>
  <em>Zhiyuan Gu<sup>1,2,*</sup> &nbsp; Qinglin Ye<sup>2,3,*</sup> &nbsp; Yu Fu<sup>2,4,*</sup> &nbsp; Shilong Xu<sup>1,2</sup><br>
  Xingyu Guo<sup>1,2</sup> &nbsp; Wenchao Du<sup>2</sup> &nbsp; Mingxue Liao<sup>1,&dagger;</sup></em>
</p>

<p>
  <sup>1</sup> Institute of Automation, CAS &nbsp; &middot; &nbsp; <sup>2</sup> University of Chinese Academy of Sciences<br>
  <sup>3</sup> Institute of Computing Technology, CAS &nbsp; &middot; &nbsp; <sup>4</sup> Shenzhen Institutes of Advanced Technology, CAS<br>
  <sup>*</sup> Equal contribution &nbsp; &middot; &nbsp; <sup>&dagger;</sup> Corresponding author
</p>

</div>

假设旧任务的标签是 *credit limit*，今天的用户却在问天气。教师很难凭这句新问题预测出 *credit*，但给出 *credit* 后，它仍然能预测出 *limit*。SPKD 在首词处保护所有合法开头的总概率，从第二个词元起匹配升温后的教师分布。

仓库包含 SPKD、UniKD 及其消融实验的参考实现。外部基线使用各自的代码，训练设置见论文附录 A 和 B。

<table>
<tr>
<td width="25%" valign="top"><strong>1.73 KiB</strong><br>150 个意图标签的 UTF-8 大小，提示词与适配器另计。</td>
<td width="25%" valign="top"><strong>+5.64 个百分点</strong><br>CLINC150 上比 UniKD 多答对 254 题，共 4,500 题。</td>
<td width="25%" valign="top"><strong>+11.11 个百分点</strong><br>十五任务分类流上相对 UniKD 的宏平均准确率提升。</td>
<td width="25%" valign="top"><strong>+10.47 个百分点</strong><br>在 Qwen3-8B 的 CLINC150 上，两种方法都结合 O-LoRA 后的差值。</td>
</tr>
</table>

前两项准确率对比使用 Qwen2.5-3B，所有差值均按未舍入分数计算。

## 方法概览

<p align="center"><img src="assets/method.png" width="100%" alt="同一学生同时学习当前任务与历史输出。上一阶段冻结的适配器给出首词合法概率和续写分布。"></p>

1. **保留输出原型。** 分类任务保存提示模板和标签文本。开放生成任务将输入字段留空，采样输出路径。
2. **保护合法开头。** 用 $P$ 和 $Q$ 表示教师和学生分给合法首词集合的总概率。仅当 $Q < P$ 时施加伯努利 KL 惩罚，允许集合内部自由重新排序。
3. **软化续写分布。** 从第二个词元到自然 EOS，使用 $T=4$ 的全词表 KL 并乘以 $T^2$。先除以各自的完整路径长度，再对原型等权平均。

[损失函数](spkd/loss.py)只使用有效预测位置。[训练代码](spkd/train.py)让学生适配器和冻结教师适配器共用同一底座。

## 快速开始

演示和 40 项测试都能在 CPU 上离线运行，无需下载模型权重或数据。我们使用 Python 3.12。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spkd.demo
python -m pytest -q
```

示例中教师的合法首词总概率固定为 0.80。学生的总概率从 0.50 增至 0.90 后，首词惩罚降为零，EOS 仍有梯度。

## 主要结果

下表采用 Qwen2.5-3B 和论文默认顺序。分类列依次为宏平均 EM 百分比与非法输出数，TRACE-8 列依次为 OP 和 BWT。

| Method | Standard CL | Long-Seq CL | CLINC150 | TRACE-8 |
|:--|--:|--:|--:|--:|
| SeqLoRA | 77.01 / 107 | 80.50 / 127 | 48.73 / 369 | 53.27 / −6.35 |
| UniKD | **77.95 / 0** | 70.16 / 27 | 59.51 / **135** | 55.29 / −3.66 |
| SPKD | 77.54 / 1 | 81.27 / 17 | 65.16 / 359 | 56.76 / −2.12 |
| O-LoRA + UniKD | 77.66 / 3 | 77.25 / **12** | 60.09 / 233 | 57.55 / −1.01 |
| O-LoRA + SPKD | 77.07 / 1 | **81.83** / 17 | **67.38** / 428 | **58.63 / −0.57** |

在五任务流上，UniKD 的准确率最高。在共享提示的意图分类上，SPKD 提高了准确率，非法输出数也有所上升。[完整主表](results/table2.csv)与[跨架构结果](results/table6.csv)列出了论文的全部九种方法。

[数据划分检查](docs/protocol.md)发现，TRACE 官方测试集中有 205 条样本的输入曾在训练集出现，涉及 67 个不同的提示。排除这些样本后，独立使用 SPKD 相对 UniKD 的提升从 +1.47 变为 +1.50 OP。

## 复现实验

[CLINC150 示例](docs/reproduction.md)演示如何用同一份首任务适配器训练和评测 SeqLoRA、UniKD 与 SPKD。其他任务流的设置和冻结 A 的用法见[实验说明](docs/protocol.md)。模型和数据需单独下载，TRACE 评测还需要上游评分器。

## 引用

```bibtex
@misc{gu2026spkd,
  title = {Lock the Start, Soften the Rest: Split-Position Knowledge Distillation for Input-Free Continual Learning},
  author = {Gu, Zhiyuan and Ye, Qinglin and Fu, Yu and Xu, Shilong and Guo, Xingyu and Du, Wenchao and Liao, Mingxue},
  year = {2026},
  eprint = {2612.14931},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.14931}
}
```

## 许可

本项目的原创代码使用 [MIT 许可证](LICENSE)。Qwen、Llama、T5 等预训练模型以及 CLINC150、TRACE 等数据集和第三方软件分别适用各自的许可条款。
