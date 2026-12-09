# OrderBench evaluation

[Run the evaluation scripts](../README.md#evaluate-your-model) · [Data and prediction formats](../data/README.md)

Run commands from the repository root. Both [evaluate_local.sh](evaluate_local.sh) and [evaluate_api.sh](evaluate_api.sh) select events, assemble task inputs, run inference, and call [metric.py](metric.py). `run.json` records the status of each condition. Each invocation gets its own numbered run directory.

## Choose a task

| Selection | Model input and expected response |
|---|---|
| `--task task1 --condition image` | Five shuffled candidate images. Return their displayed indices in chronological order. The first displayed image has index 1. |
| `--task task1 --condition global` | The same candidates plus the global event description. |
| `--task task1 --condition block` | A short consecutive cue from the true sequence, followed by the five shuffled candidates. Return indices of the candidates. |
| `--task task2` | The goal and five shuffled images. Assign each a finite progress percentage in [0, 100]. The evaluator sorts them in ascending order, keeping display order for ties. |
| `--task task3 --domain daily` or `robot` | Four chronological frames and the global description. Generate frame five. Its pixels serve as the scoring target. |

Task 1 defaults to all three conditions. The paper's main temporal-ordering table uses `image`. Prompts are grouped under [task1](task1/prompts), [task2](task2/prompts) and [task3](task3/prompts). Task 1/2 preserve the original local and API prompt variants, including system messages. Pass the same `--prompt-profile api` or `--prompt-profile local` on both transports for a matched comparison. By default each uses its historical variant and requests greedy decoding.

## Local inference

For a dense Qwen2.5-VL or Qwen3-VL checkpoint, install the optional loader dependencies in your inference environment. `MODEL_PATH` is your checkpoint directory or model ID.

```bash
python -m pip install -r requirements-local-qwen.txt
bash evaluation/evaluate_local.sh --task task1 --condition image \
  --shuffled data/daily/shuffled_daily.json --model "$MODEL_PATH"
```

**Bring another model.** Pass `--local-adapter "$ADAPTER_FILE"`, where `ADAPTER_FILE` points to a Python module you supply. It exports `create_backend(args)`, loads your checkpoint from `args.model`, and returns an object implementing the appropriate method:

| Task | Adapter method | Return value |
|---|---|---|
| 1 or 2 | `generate(messages, item_id)` | Raw response text in the prompt's JSON format. Message content contains text blocks and local image paths. |
| 3 | `generate(job)` | A dictionary with `"image"` set to a PIL image. Read the four paths in `job["reference_image_paths"]` and the event description in `job["context"]`. |

```bash
bash evaluation/evaluate_local.sh --task task3 --domain daily \
  --shuffled data/daily/shuffled_daily.json --model "$MODEL_PATH" \
  --local-adapter "$ADAPTER_FILE"
```

**Emu3.5.** For the built-in direct generator, set `EMU_REPO` to the upstream source checkout, `MODEL_PATH` to the model weights, `VISION_TOKENIZER` to the vision tokenizer and `EMU_PYTHON` to the interpreter in the Emu environment. The scoring dependencies stay in the environment that launches the command.

```bash
bash evaluation/evaluate_local.sh --task task3 --domain robot \
  --shuffled data/robot/shuffled_robot.json --model "$MODEL_PATH" \
  --emu-repo "$EMU_REPO" --vision-tokenizer "$VISION_TOKENIZER" \
  --inference-python "$EMU_PYTHON"
```

The adapter uses the supplied domain-specific prompt and sampling configuration. Its upstream revision is `8fcf1da48f9c5252fe0a0b8dc842e07b6efcd745`. Adapted code carries the [upstream notice](NOTICE) and [license](LICENSES/Apache-2.0.txt).

## API inference

Choose a service that accepts multiple images through OpenAI-compatible chat completions. Set `OPENAI_API_KEY` in the process environment, `OPENAI_BASE_URL` to the endpoint and `VISION_MODEL` to its model or deployment ID. A locally hosted service exposing the same interface also works with this entry point.

```bash
bash evaluation/evaluate_api.sh --task task2 \
  --shuffled data/robot/shuffled_robot.json --model "$VISION_MODEL" \
  --base-url "$OPENAI_BASE_URL" --prompt-profile api
```

For **Task 3**, the vision model describes the next frame and the image service renders that description. Both model IDs are chosen by the caller. Use `--image-provider openai` for an OpenAI-compatible image generation endpoint or `--image-provider dashscope` for the native asynchronous text-to-image API. The example below uses `IMAGE_BASE_URL` for the region's DashScope API root and `IMAGE_MODEL` for the chosen renderer.

```bash
bash evaluation/evaluate_api.sh --task task3 --domain robot \
  --shuffled data/robot/shuffled_robot.json --model "$VISION_MODEL" \
  --base-url "$OPENAI_BASE_URL" --image-provider dashscope \
  --image-model "$IMAGE_MODEL" --image-base-url "$IMAGE_BASE_URL"
```

Use `ORDERBENCH_IMAGE_API_KEY` for a separate image endpoint. The native DashScope renderer also accepts `DASHSCOPE_API_KEY`. The reference pipeline reads the target image's dimensions to choose an aspect-ratio bucket. Pass `--image-size WIDTHxHEIGHT` to request a fixed size supported by your renderer. `predictions.json` records the predicted description and relative path to the generated image.

## Run options

| Argument | Effect |
|---|---|
| `--shuffled FILE`, `--image-root DIR` | Use one domain's manifest. Image paths default to the manifest directory. |
| `--ids FILE` | Optional for all three tasks. Select event IDs from a JSON array in the order listed. By default the full shuffled manifest is used. |
| `--limit N` | Evaluate the first N events in the manifest or, with `--ids`, the first N selected IDs. |
| `--results-root DIR`, `--run-name NAME` | Set the output root and experiment label. Successive runs create `NAME_1`, `NAME_2`, and so on. |
| `--inference-python PATH` | Run the model in a separate interpreter while scoring in the current one. |
| `--vq-device DEVICE`, `--text-tokenizer DIR` | Choose the Emu vision tokenizer's device or supply a text tokenizer from a separate directory. |
| `--device cpu` or `cuda` | Select the Task 3 **scoring** device. The default is CPU. |

For inference alone, [run_local_model.py](run_local_model.py) and [run_api.py](run_api.py) accept the lower-level Task 1/2 names `ordering-image`, `ordering-global`, `ordering-block` and `progress`. These scripts take `--input` and `--output`, save a checkpoint after each event, and support `--resume` and `--retry-failed`. To see the Task 3 generation and checkpoint options, run `python evaluation/eval_script.py generate --help`.

## Metrics

To rescore a run or score external predictions, supply the truth manifest for the exact evaluated IDs and the corresponding prediction file. Daily Life and Robot share some IDs, so score each domain separately. [External prediction formats](../data/README.md#ranking-predictions)

```bash
python evaluation/metric.py --task task1 \
  --truth results/task1/my-model_1/truth.json \
  --predictions results/task1/my-model_1/ordering-image/predictions.json
```

For generated images, set `RUN_DIR` to your Task 3 run directory and provide both image roots. This example assumes a Daily Life run.

```bash
python evaluation/metric.py --task task3 --truth "$RUN_DIR/truth.json" \
  --predictions "$RUN_DIR/future-frame/predictions.json" \
  --image-root data/daily --generated-root "$RUN_DIR/future-frame/generated"
```

| Metric | Definition |
|---|---|
| Acc. ↑ | Exact five-frame permutation accuracy × 100 |
| L ↑ | Longest common subsequence length / 5 × 100 |
| K ↑ | 100 − number of pairwise inversions / 10 × 100 |
| P ↑ | 100 − total absolute position displacement / 12 × 100 |
| CLIP ↑ | Cosine similarity of normalized image embeddings; default ViT-B/32 |
| LPIPS ↓ | VGG perceptual distance |
| SSIM ↑ | RGB structural similarity with data range 1 |

`overall` averages over all selected events, counting invalid or missing orders as zero. `legacy_valid_only` averages only valid predictions. Inspect `per_sample` or `metrics.csv` to trace a score to its event. The paper's P is also called `normalized_F` in historical outputs.

For Task 3, read `evaluated` and `missing_or_failed` alongside the `mean` over successful image pairs. CLIP uses its own preprocessing. LPIPS and SSIM use centered black padding to equalize image sizes. The default `--lpips-range legacy-0-1` matches the reference scorer. Set `--lpips-range standard-minus1-1` to use the upstream LPIPS input range.
