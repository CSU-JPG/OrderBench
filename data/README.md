# OrderBench data

[Project overview](../README.md) · [Evaluation guide](../evaluation/README.md)

Run the commands from the repository root. Prepare one domain at a time. Daily Life and Robot can use the same event ID for different sequences.

## Prepare a domain

Run `python data/download.py` to download both domains from [CSU-JPG/OrderBench on Hugging Face](https://huggingface.co/datasets/CSU-JPG/OrderBench). The downloader places `shuffled_daily.json` in `data/daily/` and `shuffled_robot.json` in `data/robot/`, alongside the original image directories. The Parquet files in `viewer/` contain previews and are skipped during evaluation downloads.

To use another dataset repository, pass `--repo-id OWNER/REPOSITORY`, pass its Hugging Face dataset page URL with `--repo-url`, or set `ORDERBENCH_DATASET_REPO`. A command-line argument takes precedence over the environment variable. See the [download instructions](../README.md#prepare-the-data) for single-domain downloads and revision pinning.

To build a new manifest, start with five chronological images per event and a UTF-8 JSON array in `raw_daily.json` or `raw_robot.json`. For example, the following record describes the images under `data/daily/sunflower/`.

```json
[{
  "id": "sunflower",
  "type": "Plant growth",
  "subtype": "Flowering",
  "global_annotation": "A sunflower grows from a seedling to a blooming plant.",
  "image_paths": ["sunflower/1.jpg", "sunflower/2.jpg", "sunflower/3.jpg", "sunflower/4.jpg", "sunflower/5.jpg"]
}]
```

```bash
bash data/build_data.sh --domain daily --verify-images
```

On a new build, `check_data.py` validates the raw records, `shuffle.py` creates the presentation order and an ordered cue block, and the builder validates the shuffled records before publishing the file. If the destination already exists, the builder validates and reuses it even when raw annotations are absent. An invalid existing file is reported as an error.

| Option | When to use it |
|---|---|
| `--data-root DIR` | The folder containing `daily/` and `robot/` lives outside the repository. |
| `--raw FILE`, `--shuffled FILE` | Your manifest uses another name. For example, pass `--domain robot --shuffled ../data/robot/robot.json` for an existing Robot manifest in that location. |
| `--image-root DIR` | Override the base directory for image paths. A new build uses the raw manifest's directory by default. Reusing or evaluating an existing shuffled manifest uses its directory. Pass this option to both commands if the images live elsewhere. |
| `--seed N` | Choose a seed for a **new** build. The default is 42. Identical raw records in the same order and the same seed give the same result. |
| `--verify-images` | Use Pillow to check image integrity in addition to validating paths and file existence. |

You can also check either stage independently and save the findings in a JSON report.

```bash
python data/check_data.py --stage raw --input data/daily/raw_daily.json --report results/raw-check.json
python data/check_data.py --stage shuffled --input data/daily/shuffled_daily.json --verify-images --report results/shuffled-check.json
```

## Event annotations

The builder requires a unique nonempty `id`, nonempty `type`, `subtype` and `global_annotation`. The chronological raw field is `image_paths` or the legacy `image_paths_main`. For conflicting chronological fields, select the intended field with `--frames-field`. The optional `per_image_annotations` field accepts an empty list or five nonempty strings. Use relative image paths with forward slashes.

With the single raw event above and the default seed, the builder writes the following record inside the output array.

```json
{
  "id": "sunflower",
  "type": "Plant growth",
  "subtype": "Flowering",
  "global_annotation": "A sunflower grows from a seedling to a blooming plant.",
  "selected_images": ["sunflower/1.jpg", "sunflower/2.jpg", "sunflower/3.jpg", "sunflower/4.jpg", "sunflower/5.jpg"],
  "shuffled_images": ["sunflower/4.jpg", "sunflower/2.jpg", "sunflower/3.jpg", "sunflower/5.jpg", "sunflower/1.jpg"],
  "order": [5, 2, 3, 1, 4],
  "block_images": ["sunflower/2.jpg", "sunflower/3.jpg"]
}
```

| Shuffled field | Meaning |
|---|---|
| `selected_images` | Five distinct chronological frame paths. Frame five is the target for Task 3. |
| `shuffled_images` | The same five paths in the order presented for Tasks 1 and 2. |
| `order` | One-based positions in `shuffled_images` that reconstruct `selected_images`. |
| `block_images` | Two or three consecutive chronological frames, used by `task1 --condition block`. The builder supplies this field. |

For the example above, taking displayed frames `5, 2, 3, 1, 4` restores the original sequence. An event can legitimately shuffle to its original order. Use the released permutations for paper comparisons.

## Select a subset

Both evaluation scripts use every record in the supplied manifest by default. For a predefined evaluation subset, pass `--ids` with a JSON array of unique event IDs from that domain. The run’s `truth.json` records exactly which events were scored.

If you have downloaded images for only a few events, use their IDs at evaluation time. The data builder checks every event in its input manifest, so use a matching subset manifest to validate a partial download.

## Ranking predictions

Save a JSON array or JSONL file. This minimal record is accepted for either temporal ordering or progress-induced ordering:

```json
[{"id": "sunflower", "answer_order": [5, 2, 3, 1, 4], "success": true}]
```

`answer_order` must be a permutation of integers 1–5, referencing the presented `shuffled_images`. `success: false`, invalid permutations and missing predictions remain failures in the all-sample report. Duplicate or unknown IDs are errors. Evaluation reads truth from the separate `--truth` manifest.

For externally produced progress estimates, convert the five percentages in presented-image order into `answer_order` before scoring. Values must be finite numbers in [0,100]; ties preserve presented order. For example:

```python
model_progress = [75, 25, 50, 100, 0]
answer_order = sorted(range(1, 6), key=lambda i: model_progress[i - 1])
# [5, 2, 3, 1, 4]
```

The included runners do this conversion automatically and preserve raw responses (`model_answer`), parsed steps/progress, status and checkpoint metadata. A scorer consumes the resulting permutation; it does not reinterpret a raw percentage list or score percentage regression error.

## Generated-image predictions

```json
[{"id": "sunflower", "generated_image": "sunflower.png"}]
```

`generated_image` is relative to `--generated-root`. The evaluator compares it with `selected_images[4]` under `--image-root`. Missing, corrupt or out-of-root images, records marked `success: false`, and nonfinite scores are reported per sample. Means include only successfully evaluated pairs, and coverage is always included.

The generation runner adds `source_record_sha256` and `image_sha256`. The evaluator verifies these when present. External mappings with only ID/path are supported but counted as `unverified_source_mappings`; ensure they refer to the correct domain and truth manifest. No filename intersection silently removes unmatched samples.
