# OrderBench

**A Unified Benchmark for Temporal and Causal Reasoning Across Multimodal, World-Model, and Embodied AI Systems**

[Dataset on Hugging Face](https://huggingface.co/datasets/CSU-JPG/OrderBench) · [Data preparation](data/README.md) · [Evaluation guide](evaluation/README.md)

OrderBench evaluates three tasks on 4,000 five-frame sequences. Daily Life contains 2,000 sequences across 35 subcategories, and Robot contains 2,000 across 39.

![OrderBench overview showing the three tasks](assert/overview.webp)

## Installation

Download the repository and open Bash in its root directory. Install Git and Conda, then create the Python 3.12 environment.

```bash
conda create -n orderbench python=3.12 -y
conda activate orderbench
python -m pip install -r requirements.txt
```

This environment runs API inference and all three scorers. For a local model with its own dependencies, pass its Python executable with `--inference-python`. The first Task 3 scoring run downloads the CLIP and VGG weights to the local cache.

## Prepare the data

**Hugging Face release.** Run the following command to download the manifests and original frames from [CSU-JPG/OrderBench](https://huggingface.co/datasets/CSU-JPG/OrderBench) into `data/daily/` and `data/robot/`.

```bash
python data/download.py
```

To download a single domain, add `--include 'daily/**'` or `--include 'robot/**'`. To pin a dataset version, add `--revision COMMIT_HASH`.

**Your own annotations.** Place `raw_daily.json` and its images in `data/daily/`, or `raw_robot.json` and its images in `data/robot/`. Each record contains an event ID, its category and subcategory, a global description, and five image paths in chronological order. See the [annotation example](data/README.md#prepare-a-domain).

For either source, select the domain and prepare it for evaluation. Set `DOMAIN=robot` to run the Robot domain.

```bash
DOMAIN=daily
MANIFEST="data/${DOMAIN}/shuffled_${DOMAIN}.json"
bash data/build_data.sh --domain "$DOMAIN" --verify-images
```

With raw input, the script checks the annotations and images, shuffles with seed 42, and validates the resulting manifest. With an existing shuffled manifest, it validates and reuses that file. Raw annotations are optional for this path. Use the released shuffled manifests for paper comparisons to preserve the selected camera views and presentation order.

## Evaluate your model

Each command evaluates every event in `$MANIFEST` and calculates the metrics automatically. All three tasks accept `--ids FILE` to select event IDs or `--limit N` to select the first N events.

| Task | Model input | What is scored |
|---|---|---|
| `task1` · Temporal ordering | Five shuffled frames | The predicted chronological order. `--condition all` runs image-only, global-description and ordered-block conditions. |
| `task2` · Event progress | The event goal and five shuffled frames | The order obtained by sorting the five predicted progress percentages. |
| `task3` · Future-frame prediction | The first four chronological frames and the event description | The generated fifth frame compared with the held-out fifth frame. |

### Local model

Connect your local model through a Python adapter. The [local inference guide](evaluation/README.md#local-inference) defines the text and image adapter interfaces and describes the bundled Qwen loader for Tasks 1 and 2.

Set the variables for the task you are running in the same Bash session.

| Variable | Value |
|---|---|
| `MODEL_PATH` | The local text/vision model checkpoint path or model ID for Tasks 1 and 2. |
| `TEXT_ADAPTER` | The Python adapter file for that model. |
| `GENERATOR_PATH` | The image generator checkpoint path or model ID for Task 3. |
| `IMAGE_ADAPTER` | The Python adapter file for that generator. |

```bash
bash evaluation/evaluate_local.sh --task task1 --condition all --shuffled "$MANIFEST" \
  --model "$MODEL_PATH" --local-adapter "$TEXT_ADAPTER" --prompt-profile api

bash evaluation/evaluate_local.sh --task task2 --shuffled "$MANIFEST" \
  --model "$MODEL_PATH" --local-adapter "$TEXT_ADAPTER" --prompt-profile api

bash evaluation/evaluate_local.sh --task task3 --domain "$DOMAIN" --shuffled "$MANIFEST" \
  --model "$GENERATOR_PATH" --local-adapter "$IMAGE_ADAPTER"
```

### API

Tasks 1 and 2 use an OpenAI-compatible vision endpoint. For Task 3, the vision model describes the next frame and a text-to-image model renders it. Configure the vision endpoint in the same Bash session.

```bash
read -rp "Vision API base URL: " OPENAI_BASE_URL
read -rp "Vision model ID: " VISION_MODEL
read -rsp "Vision API key: " OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
```

For Task 3, also set `IMAGE_BASE_URL` and `IMAGE_MODEL` to the image endpoint and renderer ID, and export `ORDERBENCH_IMAGE_API_KEY` for a separate image endpoint. Choose an `--image-size` supported by the renderer.

```bash
bash evaluation/evaluate_api.sh --task task1 --condition all --shuffled "$MANIFEST" \
  --model "$VISION_MODEL" --base-url "$OPENAI_BASE_URL" --prompt-profile api

bash evaluation/evaluate_api.sh --task task2 --shuffled "$MANIFEST" \
  --model "$VISION_MODEL" --base-url "$OPENAI_BASE_URL" --prompt-profile api

bash evaluation/evaluate_api.sh --task task3 --domain "$DOMAIN" --shuffled "$MANIFEST" \
  --model "$VISION_MODEL" --base-url "$OPENAI_BASE_URL" --image-provider openai \
  --image-model "$IMAGE_MODEL" --image-base-url "$IMAGE_BASE_URL" --image-size 1024x1024
```

The local and API commands use the same Task 1 and Task 2 prompt variants for comparison. For the native DashScope image API, see the [API guide](evaluation/README.md#api-inference).

## Evaluation outputs

Each command creates `results/<task>/<model-or-run-name>_<number>/`. Use `--results-root DIR` to change the output location. Open `run.json` for the run status and `truth.json` for the exact events selected.

| Task | Output inside the run directory |
|---|---|
| Task 1 | Each `ordering-*` condition contains `predictions.json`, `metrics.json` and per-event `metrics.csv`. |
| Task 2 | `progress/` contains the predictions and the same ranking reports as Task 1, including exact accuracy, L, K and P. |
| Task 3 | `future-frame/generated/` contains the images. `future-frame/metrics.json` reports CLIP, LPIPS, SSIM and the number of successfully scored image pairs. |

See the [metrics guide](evaluation/README.md#metrics) to rescore saved predictions.
