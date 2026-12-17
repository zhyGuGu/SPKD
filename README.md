<p align="center">
  <img src="assets/banner.svg" width="100%" alt="SPKD">
</p>

<div align="center">

<h1>Lock the Start, Soften the Rest<br>Split-Position Knowledge Distillation<br>for Input-Free Continual Learning</h1>

<p><strong>Chinese Academy of Sciences</strong> &nbsp; &middot; &nbsp; <strong>University of Chinese Academy of Sciences</strong></p>

<p><strong>English</strong> &nbsp; / &nbsp; <a href="README_zh.md">简体中文</a></p>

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

Suppose the old label is *credit limit* and today's question is about the weather. The teacher has little reason to predict *credit*. Given *credit*, though, it can still predict *limit*. SPKD protects the total probability of valid first tokens and matches a softened teacher distribution on the rest of the label.

This repository implements SPKD, UniKD and their ablations. The external baselines use separate implementations with the settings in Appendices A and B.

<table>
<tr>
<td width="25%" valign="top"><strong>1.73 KiB</strong><br>UTF-8 label strings for 150 intents. The prompt and adapter are separate.</td>
<td width="25%" valign="top"><strong>+5.64 EM points</strong><br>Over UniKD on CLINC150, with 254 more correct answers out of 4,500.</td>
<td width="25%" valign="top"><strong>+11.11 EM points</strong><br>Over UniKD on the fifteen-task classification stream.</td>
<td width="25%" valign="top"><strong>+10.47 EM points</strong><br>SPKD vs. UniKD, both with O-LoRA, on Qwen3-8B CLINC150.</td>
</tr>
</table>

The first two gains use Qwen2.5-3B. We compute differences before rounding.

## Method overview

<p align="center"><img src="assets/method.png" width="100%" alt="Current-task supervision and prototype distillation share one student. A frozen copy of the previous adapter supplies first-token mass and continuation targets."></p>

1. **Store outputs.** Keep each task's prompt and label strings. For an open task, sample output paths with its input field empty.
2. **Protect the start.** Let $P$ and $Q$ be the teacher and student probabilities assigned to the complete set of valid first tokens. Apply Bernoulli KL only when $Q < P$. Redistributing probability among valid starts is free.
3. **Soften the rest.** Starting at the second token, match full distributions at $T=4$ with the $T^2$ multiplier. Include natural EOS. Divide each path's loss by its full length before averaging across prototypes.

The [loss implementation](spkd/loss.py) works with packed target logits. The [training loop](spkd/train.py) shares one frozen backbone between the trainable and previous adapters.

## Quickstart

The demo and 26 tests run on CPU without downloading weights or data. We used Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spkd.demo
python -m pytest -q
```

The demo holds teacher mass at 0.80. When student mass rises from 0.50 to 0.90, the first-token penalty falls to zero and the EOS gradient remains active.

## Main results

Qwen2.5-3B, primary orders. Classification cells show macro EM (%) and invalid counts. TRACE-8 cells show OP and BWT in points.

| Method | Standard CL | Long-Seq CL | CLINC150 | TRACE-8 |
|:--|--:|--:|--:|--:|
| SeqLoRA | 77.01 / 107 | 80.50 / 127 | 48.73 / 369 | 53.27 / −6.35 |
| UniKD | **77.95 / 0** | 70.16 / 27 | 59.51 / **135** | 55.29 / −3.66 |
| SPKD | 77.54 / 1 | 81.27 / 17 | 65.16 / 359 | 56.76 / −2.12 |
| O-LoRA + UniKD | 77.66 / 3 | 77.25 / **12** | 60.09 / 233 | 57.55 / −1.01 |
| O-LoRA + SPKD | 77.07 / 1 | **81.83** / 17 | **67.38** / 428 | **58.63 / −0.57** |

Uniform distillation leads on the five-task stream. On CLINC150 the split objective improves accuracy while producing more invalid outputs. The [full comparison](results/table2.csv) and [cross-architecture results](results/table6.csv) include all nine methods in the manuscript.

The [split audit](docs/protocol.md) found 205 test rows whose prompts also appear in the public TRACE training splits. These rows cover 67 distinct prompts. Excluding them changes the standalone SPKD gain from +1.47 to +1.50 OP.

## Reproducing the experiments

[Train and evaluate on CLINC150](docs/reproduction.md) using the same first-task adapter for SeqLoRA, UniKD and SPKD. The [protocol](docs/protocol.md) covers the other streams and the fixed-A option. TRACE requires the upstream scorers. Download weights and datasets separately.

## Citation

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

## License

The original code in this repository is available under the [MIT License](LICENSE). Pretrained models such as Qwen, Llama and T5, datasets including CLINC150 and TRACE, and third-party software remain subject to their respective licenses.
