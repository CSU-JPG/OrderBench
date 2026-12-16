# OrderBench

[![arXiv](assert/arxiv-badge.svg)](https://arxiv.org/abs/2612.24283)&nbsp;&nbsp;[![Dataset on Hugging Face](assert/dataset-badge.svg)](https://huggingface.co/datasets/CSU-JPG/OrderBench)&nbsp;&nbsp;[![Project website](assert/website-badge.svg)](https://csu-jpg.github.io/orderbench.github.io/)

**A Unified Benchmark for Temporal and Causal Reasoning Across Multimodal, World-Model, and Embodied AI Systems**

OrderBench evaluates three tasks on 4,000 five-frame sequences. Daily Life contains 2,000 sequences across 35 subcategories, and Robot contains 2,000 across 39.

![OrderBench overview showing the three tasks](assert/overview.webp)

## Installation

Install Git and Conda. In Bash, clone the repository and create a Python 3.12 environment. If you already have a checkout, start in its root directory and skip the first two commands.

```bash
git clone https://github.com/CSU-JPG/OrderBench.git
cd OrderBench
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

If you already downloaded the original files with the Hugging Face dataset card, reuse them by setting `DATA_ROOT` to the directory containing `daily/` and `robot/`. Run these commands instead of downloading again.

```bash
DOMAIN=daily
DATA_ROOT="/path/to/OrderBench-data"
MANIFEST="$DATA_ROOT/$DOMAIN/shuffled_${DOMAIN}.json"
bash data/build_data.sh --data-root "$DATA_ROOT" --domain "$DOMAIN" --verify-images
```

## Evaluate your model

Keep the same Bash session so `DOMAIN` and `MANIFEST` stay set. Choose either local or API inference. Start with `--limit 1` to check your setup before running a full domain. Without a limit or ID list, each command evaluates every event in `$MANIFEST` and calculates the metrics automatically.

**Task 3 subset.** The paper reports results on 300 sequences. The release contains the full domains but does not include the paper's subset IDs. To evaluate a specific subset, pass `--ids FILE` with a JSON array of event IDs for that domain, e.g. `["VideoRank_0001"]`. IDs are shared across domains. Taking the first 300 events with `--limit 300` does not reproduce the paper's selection.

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

For Task 3, also configure the image endpoint and renderer. Choose an `--image-size` supported by the renderer.

```bash
read -rp "Image API base URL: " IMAGE_BASE_URL
read -rp "Image model ID: " IMAGE_MODEL
read -rsp "Image API key: " ORDERBENCH_IMAGE_API_KEY
printf '\n'
export ORDERBENCH_IMAGE_API_KEY
```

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

See the [metrics guide](evaluation/README.md#metrics) to rescore saved predictions.
