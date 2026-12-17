# Experimental protocol

## Algorithm and settings

A single student LoRA is carried forward. At the beginning of each new task, its weights are copied into a frozen teacher on the same base. Current supervised CE is a mean over all gold tokens in the effective batch. Distillation is a mean over prototypes. In each microbatch the denominator stays fixed at the logical batch size of 16.

| Setting | CLINC150 | Standard CL | Long-Seq CL | TRACE-8 |
|:--|--:|--:|--:|--:|
| Tasks | 15 | 5 | 15 | 8 |
| Test examples | 4,500 | 38,000 | 69,844 | 7,794 |
| Updates per task | 500 | 600 | 600 | 63 per epoch |
| Warmup steps | 150 | 500 | 500 | 150 |
| Microbatch × accumulation | 4 × 4 | 4 × 4 | 4 × 4 | 2 × 8 |
| Standalone distillation weight | 0.10 | 0.10 | 0.10 | 0.50 |
| Max new tokens | 11 | 11 | 11 | [per task](../configs/trace.json) |

The runner uses rank 8, alpha 32, zero dropout, fresh AdamW per task, a linear warmup to 0.0001, betas 0.9 and 0.999, weight decay 0.01 and global norm clipping at 1. Frozen decoder-only models use bfloat16 on CUDA. T5, adapters and CPU fixtures use float32. KL uses float64. The saved adapter contains only student A and B tensors.

### Position rules

| Objective | First position | Continuation through observed EOS |
|:--|:--|:--|
| `seq` | Current-task supervision only | Current-task supervision only |
| `unikd` | Full KL, T=1 | T=1 |
| `unikd_4` | Full KL, T=4 | T=4 |
| `split_temp` | Full KL, T=1 | T=4 |
| `sym_lock` | Two-sided mass KL, T=1 | T=4 |
| `no_lock_1` / `no_lock` | Zero | T=1 / 4 |
| `spkd_1` / `spkd_2` / `spkd` | One-sided mass KL, T=1 | T=1 / 2 / 4 |

For classification, support is the union of initial label tokens sharing an instruction and options, including the current label inventory. The rotation uses earlier labels only. CLINC150 has one shared prompt. Task-specific streams cycle through earlier tasks and use their original prompt keys on current text. The first position contributes to the path length even when its loss is zero.

On TRACE, C-STANCE and FOMC use static labels and EOS. Six tasks including ScienceQA use generated paths and empty input. The first-position support for these paths is the smallest teacher nucleus with mass at least 0.90. The generation cap is 128 tokens, with up to 32 distinct paths, at most 512 draws and a minimum of eight paths. A path that reaches the cap keeps its observed tokens. The evaluator groups ScienceQA with the two closed tasks for reporting.

### Numerical checks

* [Table 2](../results/table2.csv) and [Table 6](../results/table6.csv) report the paper results for all nine methods.
* For Qwen2.5-3B CLINC150, the main UniKD averages prototypes equally and gives 2,678 correct, 135 invalid. SPKD gives 2,932 correct, 359 invalid. The difference is 254 / 4,500, or 5.64 percentage points. The token-weighted checkpoint with 58.27 EM and 148 invalid belongs to the constrained decoding and timing comparisons.
* CLINC150 Order A cycles over 112,000 paths after task 1. [Sampling seeds](../configs/sampling.json) fix the label rotation and training order for the reported runs.
* The CLINC150 prompt uses 78 bytes and the labels use 1,768 UTF-8 bytes. TRACE templates reconstruct all 15,794 public prompts. The task-specific classification templates, CLINC150 and TRACE shuffles, and empty-input generation settings are reference implementations. We have not verified exact agreement with the original training trajectories.
* LwF, O-LoRA, N-LoRA and InfLoRA use separate code. The flag `--freeze-a` keeps the first adapter's A fixed. InfLoRA constructs new orthogonal projections at each task. On TRACE the paper uses a weight of 0.25 with O-LoRA.

## Split integrity and privacy

Preparation writes separate training and test directories. The trainer reads only the current training split. Evaluation runs separately after training.

| Benchmark | Test rows | Normalized text also in train | Identical text and label |
|:--|--:|--:|--:|
| CLINC150, either order | 4,500 | 2 | 0 |
| Standard CL | 38,000 | 0 | 0 |
| Long-Seq CL | 69,844 | 0 | 0 |
| TRACE-8 | 7,794 | 205 | 144 |

The check compares Unicode NFKC text with case folding and collapsed whitespace against the union of the stream's training inputs. It measures exact text overlap after normalization. It does not detect semantic paraphrases or pretraining exposure. The two CLINC150 collisions have different labels across splits. Both methods missed both cases. Excluding those cases in a sensitivity check gives 59.54% for UniKD and 65.18% for SPKD on 4,498 examples. All reported main results retain the official split.

For Standard CL and Long-Seq CL, the loader skips dev files and applies the same [excluded test indices](../configs/exclude_test.json) to the original task files. Keep the upstream row order. Preparation checks row counts, labels and prompt structure. It records local file identifiers so subsequent changes to prepared data trigger an error.

### TRACE overlap sensitivity

In the [official TRACE release](https://github.com/BeyonderXX/TRACE), 205 of 7,794 test rows share an exact prompt with a training example before preprocessing. Excluding these rows changes the standalone SPKD gain over UniKD from +1.47 to +1.50 OP on Qwen2.5-3B in the default order.

The 205 rows in `LLM-CL-Benchmark_1000` correspond to 67 distinct prompts. In 144 rows, the answer also matches a training answer. Exact prompt matching and normalized input matching give the same counts.

| Task | Test rows with a matching prompt | Distinct matching prompts | Test rows with matching prompt and answer |
|:--|--:|--:|--:|
| Py150 | 162 | 26 | 102 |
| NumGLUE-ds | 33 | 31 | 33 |
| FOMC | 10 | 10 | 9 |
| Other five tasks | 0 | 0 | 0 |
| Total | 205 | 67 | 144 |

MeetingBank contains one empty transcript in the test set. Its prompt and reference summary are present and it remains in the denominator.

We excluded the same 205 test rows for both methods, averaged the remaining per-example scores within each task, then averaged the eight task means. The calculation uses saved per-example scores from the original runs. Training and the published results are unchanged. Each difference is SPKD minus UniKD, in OP points.

| Comparison | Official 7,794 | Excluding overlaps, 7,589 |
|:--|--:|--:|
| Standalone | +1.47 | +1.50 |
| With O-LoRA | +1.08 | +0.98 |
| Shared output paths | +0.55 | +0.50 |

[Data preparation](../spkd/data.py) writes per-task overlap counts to `audit.json`. The sensitivity comparisons use final scores from individual runs.
