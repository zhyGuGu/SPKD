# Reproduction guide

The commands below train SeqLoRA, UniKD and SPKD from the same first-task adapter. For external baselines, use the respective implementations and Appendices A and B. Run commands from the repository root. Training reads the tokenizer, configuration and safetensors weights from a local directory.

## 1. Check the implementation on CPU

```bash
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES="" python -m spkd.demo
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

The offline fixtures use randomly initialized Qwen2, Qwen3, Llama and T5 models. The tested CPU environment used Python 3.12, PyTorch 2.9.0, Transformers 5.3.0, PEFT 0.18.0, safetensors 0.6.2, SentencePiece 0.2.1 and pytest 9.0.1. The tests cover forward KL direction, the projected first-token gradient, EOS, uneven lengths, teacher immutability, checkpoint reuse and greedy evaluation after reloading. See [the protocol](protocol.md) for the scope of these checks.

## 2. Prepare CLINC150

The primary run uses [Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B), the base model, and the in-scope train/test splits of [CLINC150](https://github.com/clinc/oos-eval). Obtain the model under its own terms and set MODEL to that local snapshot. Use a fresh working directory.

```bash
export DATA_ROOT="../experiment-data"
export MODEL="../models/Qwen2.5-3B"
mkdir -p "$DATA_ROOT"
curl -fL https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json -o "$DATA_ROOT/data_full.json"
python -m spkd.data clinc --source "$DATA_ROOT/data_full.json" --out "$DATA_ROOT/clinc"
python -m spkd.check "$MODEL"
```

The final command checks label round trips, natural EOS, the length limit and rotation counts for all 112,000 paths. For the second class order, pass `--order B` to both preparation and training with a different output directory. The default training seed for both is 53. The other training seeds for the first order are 2027 and 1024.

## 3. Share the first task, then train and evaluate

Expose one available GPU before using the CUDA option. The numeric device in the example denotes the selected physical device. Each invocation uses a fresh output directory and refuses to overwrite an existing one.

```bash
export CUDA_VISIBLE_DEVICES=0
export RUNS="../experiment-runs"
python -m spkd train --model "$MODEL" --device cuda --data "$DATA_ROOT/clinc" \
  --stream clinc --objective seq --stop 1 --out "$RUNS/first"
for method in seq unikd spkd; do
  python -m spkd train --model "$MODEL" --device cuda --data "$DATA_ROOT/clinc" \
    --stream clinc --objective "$method" --k1 "$RUNS/first" --out "$RUNS/$method"
  python -m spkd evaluate --model "$MODEL" --device cuda --data "$DATA_ROOT/clinc" \
    --run "$RUNS/$method" --out "$RUNS/eval-$method"
done
```

To start from a frozen adapter, use `--k1 DIR` for a matching `K01.safetensors` and `K01.json` or pass `--k1 PATH/endpoint.pt` for an original first-task checkpoint. The loader reads tensor dictionaries on CPU with `weights_only=True`. It checks the stage and available metadata for wrapped adapters, then validates all parameter names, shapes, types and finite values before copying. A bare tensor dictionary does not identify its training data or seed. Verify its origin before reuse. The distribution contains no trained weights.

Use `--stage 5` or `--stage 10` in the evaluation command for earlier snapshots. CLINC150 uses `--clinc-inv all` by default. Set `--clinc-inv seen` to count well-formed labels from later tasks as invalid. The selected mode is recorded in `scores.json`. Evaluation scores all seen tasks by exact token sequence with natural EOS and reports macro EM and total invalid count. Classification outputs contain aggregates only. The `--freeze-a` switch applies from the second task. For paired comparisons, supply the same `--k1`, order, data, prompt file, seed and backbone.

## 4. Standard and long classification streams

Use the [O-LoRA CL_Benchmark](https://github.com/cmnfriend/O-LoRA/tree/main/CL_Benchmark) directory, with the original task folders and JSON files. Preserve the original row order because the test exclusions use row indices. The loader ignores the dev split.

```bash
python -m spkd.data standard --source "$DATA_ROOT/CL_Benchmark" --out "$DATA_ROOT/standard"
python -m spkd.data long --source "$DATA_ROOT/CL_Benchmark" --out "$DATA_ROOT/long"
```

Repeat the shared first-task commands with matching `--stream` and `--data` values. Give each stream a separate run root. Use a compatible T5-base safetensors snapshot for the encoder-decoder setting. The [prompt file](../configs/prompts.json) can be replaced with `--prompts PATH` in both training and evaluation.

## 5. TRACE-8

Prepare TRACE in a fresh directory if upgrading from an earlier release. The original input split preserves leading whitespace and the Py150 suffix inside the text field. Use the [official TRACE release](https://github.com/BeyonderXX/TRACE). Download the benchmark archive linked from its README. Extract the eight task folders in `TRACE-Benchmark/LLM-CL-Benchmark_1000`. Preparation checks split sizes, separates task prompts from inputs and counts train/test overlap. It skips `eval.json` and the extra replay dataset.

```bash
export TRACE_ROOT="$DATA_ROOT/TRACE-Benchmark/LLM-CL-Benchmark_1000"
python -m spkd.data trace --source "$TRACE_ROOT" --out "$DATA_ROOT/trace"
python -m spkd train --model "$MODEL" --device cuda --stream trace --data "$DATA_ROOT/trace" \
  --objective spkd --out "$RUNS/trace-spkd"
for k in 1 2 3 4 5 6 7 8; do
  python -m spkd evaluate --model "$MODEL" --device cuda --data "$DATA_ROOT/trace" \
    --run "$RUNS/trace-spkd" --stage "$k" --out "$RUNS/trace-eval-$k"
done
```

For multiple methods, use the shared first-task procedure in step 3. Use order B for reverse, with the default reverse seed 2027. The code writes predictions for the newly acquired task at stages 1 through 7 and all tasks at stage 8. Use the upstream task scorers with predictions in file order and the corresponding test answers. Put their scores in a JSON object with three fields.

* `order` is the ordered array of eight task names.
* `acquired` maps the first seven names to their scores immediately after learning each task.
* `final` maps all eight names to final scores.

Pass scores as fractions in [0, 1]. Run `python -m spkd trace-metrics PATH` for OP, BWT, old-task acquisition and final means, and the closed and open group means. BWT uses the seven earlier tasks. For exact comparisons, match the data release, templates, output limits and scorer version. The TRACE input cap of 1,024 tokens includes both instruction and answer suffix. Long inputs keep the latest text that fits between them. Targets include natural EOS when it fits within 256 tokens. The trainer writes each generated bank to `KNN.bank.json` with its prompt IDs and token paths. See the protocol for the sampling settings.

### Optional TRACE scoring adapter

With the upstream TRACE evaluators on the Python path and their own metric dependencies installed, the following reads the per-stage output folders above. The 20Minuten scorer receives the complete source prompt, as in the benchmark. The scorer requires the upstream SARI dependencies. The adapter follows the upstream evaluator return formats for Py150 and SARI, and retains empty outputs in the denominator.

```bash
python -m spkd.trace_score --data "$DATA_ROOT/trace" --predictions "$RUNS" --out "$RUNS/trace-scores.json"
python -m spkd trace-metrics "$RUNS/trace-scores.json"
```

The offline tests exercise the adapter against fixture scorers. Full scoring requires the upstream evaluators and their metric assets.

For a custom data conversion, pass `--wrappers PATH` at preparation time. Supply a JSON dictionary of exact source templates, one per task, each with a single literal `{text}`. A supplied template removes the wrapper from each prompt/answer object. For bare input/answer arrays, use `{text}` alone. This marks the run as custom. Use the default templates for comparisons with the paper.
