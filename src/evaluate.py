"""Generate test metrics and error artifacts from a manifest and predictions."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re


METRIC_FIELDS = [
    "dataset", "family", "run_id", "split", "seed", "manifest_sha256", "n_test",
    "accuracy", "macro_f1", "images_per_second", "model_params", "device",
    "batch_size", "warmup_passes", "timed_passes", "timed_images", "elapsed_seconds",
]


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(manifest_path, prediction_path, output):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
    name, family, run_id = (prediction[key] for key in ("dataset", "family", "run_id"))
    digest = hashlib.sha256(raw).hexdigest()
    if (
        manifest["schema_version"] != 1 or prediction["schema_version"] != 1
        or prediction["manifest_sha256"] != digest
        or prediction["seed"] != manifest["seed"]
        or prediction["split"] != "test"
        or name not in {"food101", "imagenette"}
        or family not in {"global", "local", "deep_features", "end_to_end"}
        or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", run_id)
    ):
        raise ValueError("预测文件元数据与接口或清单不一致")

    dataset = manifest["datasets"][name]
    classes = dataset["classes"]
    records = dataset["test"]
    predicted = prediction["y_pred"]
    if prediction["classes"] != classes or prediction["paths"] != [
        row["path"] for row in records
    ] or len(predicted) != len(records) or not records:
        raise ValueError("预测必须覆盖清单中的全部测试样本，且顺序一致")

    params = prediction["model_params"]
    timing = prediction["timing"]
    batch, warmups, passes, timed_images, seconds, device = (
        timing[key] for key in (
            "batch_size", "warmup_passes", "timed_passes",
            "timed_images", "elapsed_seconds", "device",
        )
    )
    if (
        type(params) is not int or params < 0 or type(batch) is not int or batch < 1
        or type(warmups) is not int or warmups != 1
        or type(passes) is not int or passes != 3
        or type(timed_images) is not int or timed_images != passes * len(records)
        or type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0
        or type(device) is not str or not device.strip()
    ):
        raise ValueError("参数量或计时字段不合规")

    indices = {label: index for index, label in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]
    errors = []
    for row, label in zip(records, predicted):
        true = row["label"]
        matrix[indices[true]][indices[label]] += 1
        if true != label:
            errors.append({"path": row["path"], "true_label": true, "pred_label": label})

    correct = sum(row[index] for index, row in enumerate(matrix))
    f1_scores = []
    for index, row in enumerate(matrix):
        denominator = sum(row) + sum(others[index] for others in matrix)
        f1_scores.append(2 * row[index] / denominator if denominator else 0)

    output.mkdir(parents=True, exist_ok=True)
    row = {
        "dataset": name, "family": family, "run_id": run_id,
        "split": "test", "seed": manifest["seed"], "manifest_sha256": digest,
        "n_test": len(records), "accuracy": correct / len(records),
        "macro_f1": sum(f1_scores) / len(classes),
        "images_per_second": timed_images / seconds, "model_params": params,
        "device": device, "batch_size": batch, "warmup_passes": warmups,
        "timed_passes": passes, "timed_images": timed_images, "elapsed_seconds": seconds,
    }
    write_csv(output / "metrics.csv", METRIC_FIELDS, [row])
    with (output / "confusion.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_label", *classes])
        writer.writerows([label, *counts] for label, counts in zip(classes, matrix))
    with (output / "errors.jsonl").open("w", encoding="utf-8") as stream:
        for error in errors:
            stream.write(json.dumps(error, ensure_ascii=False) + "\n")
    print(f"{name}/{family}/{run_id}: n={len(records)}, errors={len(errors)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.manifest, args.pred, args.output_dir)


if __name__ == "__main__":
    main()
