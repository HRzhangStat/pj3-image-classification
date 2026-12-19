"""Train linear heads on frozen ResNet-18 features and benchmark online CPU inference."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import re
import resource
import shlex
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import numpy as np
from PIL import Image
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


REPO = Path(__file__).resolve().parents[1]
SEED = 42
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
DATASET_COUNTS = {"food101": (4050, 450, 1500), "imagenette": (8525, 944, 3925)}
C_VALUES = (0.01, 0.1, 1.0)
MAX_ITER = 5000
TOL = 1e-4
FAMILY = "deep_features"
WARMUP_PASSES = 1
TIMED_PASSES = 3


def read_inputs(args):
    raw = args.manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    if manifest["schema_version"] != 1 or manifest["seed"] != SEED:
        raise ValueError("Expected manifest v1 with seed 42")
    if manifest["smoke"] is not args.smoke:
        raise ValueError("The manifest smoke flag must match --smoke")
    dataset = manifest["datasets"][args.dataset]
    if not args.smoke:
        expected = (REPO / "outputs/data/manifest.sha256").read_text().strip()
        if digest != expected:
            raise ValueError(f"Manifest SHA-256 differs from package A: {digest}")
        if tuple(len(dataset[s]) for s in ("train", "val", "test")) != DATASET_COUNTS[args.dataset]:
            raise ValueError("Unexpected official split sizes")
    for split in ("train", "val", "test"):
        for row in dataset[split]:
            if not (args.root / row["path"]).is_file():
                raise FileNotFoundError(args.root / row["path"])
    return dataset, digest


def decoded_image(path):
    with Image.open(path) as image:
        image.load()
        return image.copy()


@torch.inference_mode()
def extract(model, transform, root, rows, batch_size):
    batches = []
    for offset in range(0, len(rows), batch_size):
        items = rows[offset:offset + batch_size]
        inputs = torch.stack([
            transform(decoded_image(root / row["path"]).convert("RGB")) for row in items
        ])
        batches.append(model(inputs).numpy())
    return np.concatenate(batches)


def fit_heads(train, train_labels, val, val_labels, classes, identity):
    scaler = StandardScaler().fit(train)
    train = scaler.transform(train)
    val = scaler.transform(val)
    best_key = (-1.0, -1.0)
    best_head = None
    logs = []
    for name, classifier in (("linear_svm", LinearSVC), ("logistic_regression", LogisticRegression)):
        for c in C_VALUES:
            options = {"dual": False} if name == "linear_svm" else {"solver": "lbfgs"}
            parameters = {
                "classifier": name, "C": c, "max_iter": MAX_ITER, "tol": TOL,
                "random_state": SEED, **options,
            }
            head = classifier(C=c, max_iter=MAX_ITER, tol=TOL, random_state=SEED, **options)
            trial = f"{name}-c{c:g}"
            start = perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                head.fit(train, train_labels)
            for stage, x, labels in (("train", train, train_labels), ("val", val, val_labels)):
                predicted = head.predict(x)
                accuracy = float(accuracy_score(labels, predicted))
                macro_f1 = float(f1_score(
                    labels, predicted, labels=classes, average="macro", zero_division=0
                ))
                logs.append({
                    **identity, "trial_id": trial, "stage": stage, "step": 1,
                    "elapsed_seconds": perf_counter() - start, "loss": None,
                    "accuracy": accuracy, "macro_f1": macro_f1, "hyperparameters": parameters,
                })
            key = (macro_f1, accuracy)
            if key > best_key:
                best_key = key
                best_head = head
                selected = logs[-1]
            print(f"{trial}: val macro-F1={macro_f1:.6f} accuracy={accuracy:.6f}", flush=True)
    return scaler, best_head, selected, logs


@torch.inference_mode()
def benchmark(model, transform, scaler, head, root, rows):
    predictions = None
    elapsed = 0.0
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for pass_index in range(WARMUP_PASSES + TIMED_PASSES):
            timed = pass_index >= WARMUP_PASSES
            current = []
            for row in rows:
                image = decoded_image(root / row["path"])
                start = perf_counter()
                inputs = transform(image.convert("RGB")).unsqueeze(0)
                feature = model(inputs).numpy()
                label = head.predict(scaler.transform(feature))[0]
                if timed:
                    elapsed += perf_counter() - start
                current.append(str(label))
            if predictions is not None and predictions != current:
                raise RuntimeError("Online prediction changed between benchmark passes")
            predictions = current
            print(f"CPU benchmark pass {pass_index + 1}/{WARMUP_PASSES + TIMED_PASSES}", flush=True)
    return predictions, {
        "device": "cpu", "batch_size": 1, "warmup_passes": WARMUP_PASSES,
        "timed_passes": TIMED_PASSES, "timed_images": TIMED_PASSES * len(rows),
        "elapsed_seconds": elapsed,
    }


def environment():
    cpu = platform.processor()
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {
        "host": socket.gethostname(), "cpu": cpu, "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in (
            "torch", "torchvision", "numpy", "scipy", "scikit-learn", "Pillow", "threadpoolctl"
        )},
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def write_error_notes(path, rows, predictions):
    mistakes = [(r["label"], p, r["path"]) for r, p in zip(rows, predictions) if r["label"] != p]
    counts = Counter((true, pred) for true, pred, _ in mistakes)
    lines = ["# 深度特征法误差分析", ""]
    if not mistakes:
        lines.append("本次运行的测试样本全部分类正确。")
    for (true, pred), count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:3]:
        example = next(path for t, p, path in mistakes if (t, p) == (true, pred))
        lines.append(f"- {true} → {pred} 共 {count} 张，样例路径 `{example}`。")
    if mistakes:
        lines.extend([
            "",
            "可在验证集上比较默认中央裁剪与保留完整画面的预处理，并按混淆类统计召回率，"
            "检验主体被裁切是否会放大上述混淆。混淆类别及样例可在 errors.jsonl 逐条核对。",
        ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args, argv):
    dataset, digest = read_inputs(args)
    identity = {
        "schema_version": 1, "dataset": args.dataset, "family": FAMILY,
        "run_id": args.run_id, "seed": SEED,
    }
    destination = args.output_root / args.dataset / FAMILY / args.run_id
    if destination.exists():
        raise FileExistsError(destination)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_interop_threads(1)
    torch.set_num_threads(args.feature_threads)

    model = resnet18(weights=WEIGHTS)
    feature_dim = model.fc.in_features
    model.fc = nn.Identity()
    model.eval().requires_grad_(False)
    transform = WEIGHTS.transforms()
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.rsplit("/", 1)[-1]
    with checkpoint.open("rb") as stream:
        weight_hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            weight_hasher.update(chunk)

    start = perf_counter()
    with threadpool_limits(limits=args.feature_threads):
        train, val = (
            extract(model, transform, args.root, dataset[s], args.feature_batch_size)
            for s in ("train", "val")
        )
    extraction_seconds = perf_counter() - start
    with threadpool_limits(limits=1):
        scaler, head, selected, logs = fit_heads(
            train, [r["label"] for r in dataset["train"]],
            val, [r["label"] for r in dataset["val"]], dataset["classes"], identity,
        )
    fit_seconds = perf_counter() - start - extraction_seconds
    params = {
        "frozen_backbone_parameters": sum(p.numel() for p in model.parameters()),
        "frozen_backbone_running_statistics": sum(
            b.numel() for name, b in model.named_buffers()
            if name.endswith(("running_mean", "running_var"))
        ),
        "standardizer": int(scaler.mean_.size + scaler.scale_.size),
        "classifier": int(head.coef_.size + head.intercept_.size),
    }

    rows = dataset["test"]
    predictions, timing = benchmark(model, transform, scaler, head, args.root, rows)
    metadata = {**identity, "manifest_sha256": digest}
    config = {
        **metadata, "smoke": args.smoke, "command": shlex.join(["python", "experiments/deep_features.py", *argv]),
        "hyperparameters": {
            "backbone": "resnet18", "weights": f"ResNet18_Weights.{WEIGHTS.name}",
            "weights_url": WEIGHTS.url, "weights_sha256": weight_hasher.hexdigest(),
            "feature_layer": "avgpool", "feature_dim": feature_dim,
            "preprocessing": {
                "color": "RGB", "resize_short_edge": transform.resize_size[0],
                "center_crop": transform.crop_size, "interpolation": transform.interpolation.value,
                "mean": transform.mean, "std": transform.std, "antialias": transform.antialias,
                "augmentation": None,
            },
            "standardizer": "StandardScaler fitted on train",
            "selected_trial": selected["trial_id"],
            "selected_classifier": selected["hyperparameters"],
            "inference_parameter_counts": params,
            "trainable_backbone_parameters": 0,
            "trainable_classifier_parameters": params["classifier"],
        },
        "training": {
            "device": "cpu", "feature_batch_size": args.feature_batch_size,
            "feature_threads": args.feature_threads, "classifier_threads": 1, "benchmark_threads": 1,
            "samples": {s: len(dataset[s]) for s in ("train", "val", "test")},
            "feature_extraction_seconds": extraction_seconds, "classifier_search_seconds": fit_seconds,
            "training_seconds": extraction_seconds + fit_seconds,
            "selection": "Validation macro-F1, then accuracy, then first candidate in logged order",
            "deterministic_algorithms": True,
        },
        "environment": environment(),
    }
    prediction = {
        **metadata, "split": "test", "classes": dataset["classes"],
        "paths": [row["path"] for row in rows], "y_pred": predictions,
        "model_params": sum(params.values()), "timing": timing,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.run_id}-", dir=destination.parent) as staging:
        output = Path(staging) / "run"
        output.mkdir()
        write_json(output / "config.json", config)
        write_json(output / "pred.json", prediction)
        with (output / "train.jsonl").open("w", encoding="utf-8") as stream:
            for row in logs:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        subprocess.run([
            sys.executable, str(REPO / "src/evaluate.py"), "--manifest", str(args.manifest),
            "--pred", str(output / "pred.json"), "--output-dir", str(output),
        ], check=True)
        for filename in ("metrics.csv", "confusion.csv"):
            csv_path = output / filename
            csv_path.write_bytes(csv_path.read_bytes().replace(b"\r\n", b"\n"))
        write_error_notes(output / "error_notes.md", rows, predictions)
        output.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_COUNTS, required=True)
    parser.add_argument("--run-id", default="resnet18-linear")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--feature-batch-size", type=int, default=32)
    parser.add_argument("--feature-threads", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id):
        parser.error("invalid --run-id")
    if min(args.feature_batch_size, args.feature_threads) < 1:
        parser.error("batch size and feature thread count must be positive")
    if args.smoke and args.output_root == Path("outputs/runs"):
        parser.error("smoke outputs require an independent --output-root")
    run(args, sys.argv[1:])


if __name__ == "__main__":
    main()
