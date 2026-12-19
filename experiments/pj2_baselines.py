"""Reproduce the PJ2 global colour and local SIFT/BoVW baselines on the PJ3 manifest.

Both baselines are fitted on the training split only, selected on the validation
split, and finally evaluated once on the frozen test split.  The test benchmark
uses one CPU thread, batch size 1, one full warm-up pass and three timed passes,
starting from the decoded image (disk reads, decoding and model loading are
outside the timer).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import cv2
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


REPO = Path(__file__).resolve().parents[1]
SEED = 42
FAMILIES = ("global", "local")
DATASET_COUNTS = {"food101": (4050, 450, 1500), "imagenette": (8525, 944, 3925)}
GLOBAL_BINS = (8, 16, 32)
LOCAL_VOCABS = (64, 128, 256)
MAX_DESC_PER_IMAGE = 50
SIFT_DIM = 128
CLASSIFIER_SPECS = (
    {"classifier": "knn", "n_neighbors": 5, "weights": "uniform", "metric": "euclidean"},
    {"classifier": "rbf_svm", "C": 1.0, "kernel": "rbf", "gamma": "scale"},
    {"classifier": "rbf_svm", "C": 10.0, "kernel": "rbf", "gamma": "scale"},
    {"classifier": "logistic_regression", "C": 0.1},
    {"classifier": "logistic_regression", "C": 1.0},
    {"classifier": "logistic_regression", "C": 10.0},
)
WARMUP_PASSES = 1
TIMED_PASSES = 3


# ---------------------------------------------------------------------------
# Input and environment helpers
# ---------------------------------------------------------------------------


def read_inputs(args):
    raw = args.manifest.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    if manifest.get("schema_version") != 1 or manifest.get("seed") != SEED:
        raise ValueError("Expected manifest v1 with seed 42")
    if bool(manifest.get("smoke")) != args.smoke:
        raise ValueError("The manifest smoke flag must match --smoke")
    dataset = manifest["datasets"][args.dataset]
    if not args.smoke:
        expected = (REPO / "outputs/data/manifest.sha256").read_text(encoding="utf-8").strip()
        if digest != expected:
            raise ValueError(f"Manifest SHA-256 differs from package A: {digest}")
        counts = tuple(len(dataset[split]) for split in ("train", "val", "test"))
        if counts != DATASET_COUNTS[args.dataset]:
            raise ValueError("Unexpected official split sizes")
    for split in ("train", "val", "test"):
        for row in dataset[split]:
            if not (args.root / row["path"]).is_file():
                raise FileNotFoundError(args.root / row["path"])
    return dataset, digest


def peak_rss_mib():
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        return round((peak or info.rss) / (1024 * 1024), 1)
    except Exception:
        try:
            import resource

            value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return round(value / 1024 if sys.platform != "darwin" else value / (1024 * 1024), 1)
        except Exception:
            return None


def cpu_name():
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        for line in cpu_info.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def package_versions():
    names = ("numpy", "scipy", "scikit-learn", "opencv-python-headless", "Pillow", "threadpoolctl")
    result = {}
    for name in names:
        try:
            reported = version(name)
        except PackageNotFoundError:
            reported = None
        if reported is None and name == "opencv-python-headless":
            try:
                reported = version("opencv-python")
            except PackageNotFoundError:
                reported = None
        if reported is None and name == "opencv-python-headless":
            reported = cv2.__version__
        # Some environments redact package metadata; the imported module version
        # is then the only verifiable value for OpenCV.
        if name == "opencv-python-headless" and not re.fullmatch(r"\d+(\.\d+)+.*", str(reported)):
            reported = cv2.__version__
        result[name] = reported
    return result


def environment():
    return {
        "host": platform.node(),
        "cpu": cpu_name(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": package_versions(),
        "peak_rss_mib": peak_rss_mib(),
    }


# ---------------------------------------------------------------------------
# Image decoding and features
# ---------------------------------------------------------------------------


def decode_image(path):
    """Return a decoded BGR uint8 image.  This is done outside the timed region."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Could not decode image: {path}")
    return image


def hsv_histogram(image_bgr, bins):
    """Per-channel HSV histogram, concatenated and L1-normalised (3 * bins)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ranges = ((0, 180), (0, 256), (0, 256))
    parts = []
    for channel, (low, high) in enumerate(ranges):
        hist = cv2.calcHist([hsv], [channel], None, [bins], [low, high])
        parts.append(hist.reshape(-1).astype(np.float32))
    vector = np.concatenate(parts)
    total = float(vector.sum())
    if total > 0:
        vector /= total
    return vector.astype(np.float32)


def sift_descriptors(image_bgr, sift):
    """Return an (n, 128) float32 descriptor array; empty images yield (0, 128)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None or len(descriptors) == 0:
        return np.zeros((0, SIFT_DIM), dtype=np.float32)
    descriptors = np.asarray(descriptors, dtype=np.float32)
    descriptors = descriptors[np.isfinite(descriptors).all(axis=1)]
    return np.ascontiguousarray(descriptors, dtype=np.float32)


def encode_descriptors(descriptors, centers):
    """BoVW histogram of nearest vocabulary centres; L1-normalised.

    A sample without descriptors (or a vocabulary without centres) produces an
    all-zero histogram instead of NaN; the zero vector is a valid encoding and
    lets StandardScaler keep such columns at unit scale.
    """
    size = centers.shape[0]
    histogram = np.zeros(size, dtype=np.float32)
    if descriptors is None or len(descriptors) == 0 or size == 0:
        return histogram
    descriptors = np.asarray(descriptors, dtype=np.float32)
    centers = np.asarray(centers, dtype=np.float32)
    distances = (
        np.einsum("ij,ij->i", descriptors, descriptors)[:, None]
        + np.einsum("ij,ij->i", centers, centers)[None, :]
        - 2.0 * (descriptors @ centers.T)
    )
    words = np.argmin(distances, axis=1)
    histogram = np.bincount(words, minlength=size).astype(np.float32)
    total = float(histogram.sum())
    if total > 0:
        histogram /= total
    return histogram


def fit_vocabulary(samples, size):
    """MiniBatchKMeans vocabulary fitted on training descriptors only."""
    if samples.shape[0] == 0:
        # Degenerate synthetic fixtures have no SIFT keypoints at all.  Keeping
        # a zero vocabulary makes the BoVW path return the explicit zero vector.
        return np.zeros((size, SIFT_DIM), dtype=np.float32)
    clusters = min(size, samples.shape[0])
    model = MiniBatchKMeans(
        n_clusters=clusters,
        random_state=SEED,
        batch_size=4096,
        n_init=3,
        max_iter=100,
        reassignment_ratio=0.01,
    )
    model.fit(samples)
    centers = np.asarray(model.cluster_centers_, dtype=np.float32)
    if clusters < size:
        padding = np.zeros((size - clusters, SIFT_DIM), dtype=np.float32)
        centers = np.vstack([centers, padding])
    return centers


# ---------------------------------------------------------------------------
# Worker functions (top level so they can be spawned on Windows)
# ---------------------------------------------------------------------------

_SIFT = None
_CENTERS = None
_BINS = None
_MAX_SAMPLE = MAX_DESC_PER_IMAGE


def _init_sift_worker(max_per_image, centers):
    global _SIFT, _CENTERS, _MAX_SAMPLE
    cv2.setNumThreads(1)
    _SIFT = cv2.SIFT_create()
    _CENTERS = centers
    _MAX_SAMPLE = max_per_image


def _sample_worker(path):
    image = decode_image(path)
    descriptors = sift_descriptors(image, _SIFT)
    if len(descriptors) == 0:
        return descriptors
    return descriptors[:_MAX_SAMPLE]


def _encode_worker(path):
    image = decode_image(path)
    descriptors = sift_descriptors(image, _SIFT)
    return np.concatenate([encode_descriptors(descriptors, center) for center in _CENTERS])


def _init_global_worker(bins_list):
    global _BINS
    cv2.setNumThreads(1)
    _BINS = list(bins_list)


def _global_worker(path):
    image = decode_image(path)
    return np.concatenate([hsv_histogram(image, bins) for bins in _BINS])


def parallel_map(worker, items, workers, initializer, initargs, chunksize):
    if workers <= 1:
        initializer(*initargs)
        return [worker(item) for item in items]
    with ProcessPoolExecutor(
        max_workers=workers, initializer=initializer, initargs=initargs
    ) as pool:
        return list(pool.map(worker, items, chunksize=chunksize))


# ---------------------------------------------------------------------------
# Training and model selection
# ---------------------------------------------------------------------------


def make_classifier(spec):
    if spec["classifier"] == "knn":
        return KNeighborsClassifier(
            n_neighbors=spec["n_neighbors"], weights=spec["weights"],
            metric=spec["metric"], n_jobs=-1,
        )
    if spec["classifier"] == "rbf_svm":
        return SVC(
            C=spec["C"], kernel=spec["kernel"], gamma=spec["gamma"],
            cache_size=1000, random_state=SEED,
        )
    if spec["classifier"] == "logistic_regression":
        return LogisticRegression(
            C=spec["C"], solver="lbfgs", tol=1e-4, max_iter=1000, random_state=SEED,
        )
    raise ValueError(spec["classifier"])


def classifier_description(spec):
    if spec["classifier"] == "knn":
        return {
            **spec, "library": "sklearn.neighbors.KNeighborsClassifier",
            "n_jobs": -1, "standardizer": "StandardScaler fitted on train",
        }
    if spec["classifier"] == "rbf_svm":
        return {
            **spec, "library": "sklearn.svm.SVC", "cache_size": 1000,
            "probability": False, "decision_function_shape": "ovr",
            "tol": 1e-3, "random_state": SEED,
            "standardizer": "StandardScaler fitted on train",
        }
    return {
        **spec, "library": "sklearn.linear_model.LogisticRegression",
        "penalty": "l2", "solver": "lbfgs", "tol": 1e-4,
        "max_iter": 1000, "fit_intercept": True,
        "standardizer": "StandardScaler fitted on train",
    }


def scores(labels, predictions, classes):
    accuracy = float(accuracy_score(labels, predictions))
    macro_f1 = float(f1_score(
        labels, predictions, labels=classes, average="macro", zero_division=0
    ))
    return accuracy, macro_f1


def trial_id(feature_tag, spec):
    classifier = spec["classifier"].replace("_", "-")
    if spec["classifier"] == "knn":
        return f"{feature_tag}-{classifier}-k{spec['n_neighbors']}"
    return f"{feature_tag}-{classifier}-c{spec['C']:g}"


def search_classifiers(
    family, feature_tag, feature_hyperparameters, X_train, y_train, X_val, y_val, classes, logs
):
    """Fit one scaler per feature representation and compare all classifiers."""
    scaler = StandardScaler().fit(X_train)
    train_scaled = scaler.transform(X_train)
    val_scaled = scaler.transform(X_val)
    best = None
    best_key = None
    for spec in CLASSIFIER_SPECS:
        name = trial_id(feature_tag, spec)
        parameters = {
            "feature_family": "hsv_hist" if family == "global" else "sift_bovw",
            **feature_hyperparameters,
            **classifier_description(spec),
        }
        classifier = make_classifier(spec)
        start = perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            classifier.fit(train_scaled, y_train)
        train_prediction = classifier.predict(train_scaled)
        train_seconds = perf_counter() - start
        train_accuracy, train_f1 = scores(y_train, train_prediction, classes)
        identity = {
            "schema_version": 1, "family": family, "trial_id": name,
            "step": 1, "loss": None, "hyperparameters": parameters,
        }
        logs.append({
            **identity, "stage": "train", "elapsed_seconds": float(train_seconds),
            "accuracy": train_accuracy, "macro_f1": train_f1,
        })
        val_prediction = classifier.predict(val_scaled)
        val_seconds = perf_counter() - start
        val_accuracy, val_f1 = scores(y_val, val_prediction, classes)
        logs.append({
            **identity, "stage": "val", "elapsed_seconds": float(val_seconds),
            "accuracy": val_accuracy, "macro_f1": val_f1,
        })
        print(
            f"{name}: train acc={train_accuracy:.4f} f1={train_f1:.4f} | "
            f"val acc={val_accuracy:.4f} f1={val_f1:.4f}",
            flush=True,
        )
        key = (val_f1, val_accuracy)
        if best is None or key > best_key:
            best_key = key
            best = {
                "trial_id": name, "spec": spec, "scaler": scaler,
                "classifier": classifier, "feature_hyperparameters": feature_hyperparameters,
                "val_accuracy": val_accuracy, "val_macro_f1": val_f1,
            }
    return best


def fit_global(dataset, args, logs):
    y_train = [row["label"] for row in dataset["train"]]
    y_val = [row["label"] for row in dataset["val"]]
    classes = dataset["classes"]
    paths = [str(args.root / row["path"]) for row in dataset["train"] + dataset["val"]]
    start = perf_counter()
    matrix = np.stack(parallel_map(
        _global_worker, paths, args.workers, _init_global_worker, (list(GLOBAL_BINS),), 16
    ))
    feature_seconds = perf_counter() - start
    widths = [3 * bins for bins in GLOBAL_BINS]
    offsets = np.cumsum([0, *widths])
    split = len(dataset["train"])
    features = {}
    for index, bins in enumerate(GLOBAL_BINS):
        part = matrix[:, offsets[index]:offsets[index + 1]]
        features[bins] = (part[:split], part[split:])
    best = None
    best_key = None
    search_start = perf_counter()
    for bins in GLOBAL_BINS:
        train_features, val_features = features[bins]
        result = search_classifiers(
            "global", f"hsv-bins{bins}", {"bins": bins, "color_space": "HSV",
                                          "normalization": "L1", "histogram_channels": "H,S,V"},
            train_features, y_train, val_features, y_val, classes, logs,
        )
        key = (result["val_macro_f1"], result["val_accuracy"])
        if best is None or key > best_key:
            best_key = key
            best = result
            best["bins"] = bins
    search_seconds = perf_counter() - search_start
    return {
        "best": best, "feature_seconds": feature_seconds,
        "vocabulary_seconds": 0.0, "search_seconds": search_seconds,
        "training_seconds": feature_seconds + search_seconds,
        "encoding_seconds": 0.0,
    }


def fit_local(dataset, args, logs):
    classes = dataset["classes"]
    y_train = [row["label"] for row in dataset["train"]]
    y_val = [row["label"] for row in dataset["val"]]
    train_paths = [str(args.root / row["path"]) for row in dataset["train"]]
    val_paths = [str(args.root / row["path"]) for row in dataset["val"]]

    start = perf_counter()
    samples = parallel_map(
        _sample_worker, train_paths, args.workers, _init_sift_worker,
        (MAX_DESC_PER_IMAGE, None), 16,
    )
    samples = np.concatenate(samples, axis=0)
    sampling_seconds = perf_counter() - start

    start = perf_counter()
    vocabularies = [fit_vocabulary(samples, size) for size in LOCAL_VOCABS]
    vocabulary_seconds = perf_counter() - start

    start = perf_counter()
    centers = [vocab for vocab in vocabularies]
    train_matrix = np.stack(parallel_map(
        _encode_worker, train_paths, args.workers, _init_sift_worker,
        (MAX_DESC_PER_IMAGE, centers), 16,
    ))
    val_matrix = np.stack(parallel_map(
        _encode_worker, val_paths, args.workers, _init_sift_worker,
        (MAX_DESC_PER_IMAGE, centers), 16,
    ))
    encoding_seconds = perf_counter() - start
    widths = list(LOCAL_VOCABS)
    offsets = np.cumsum([0, *widths])
    features = {}
    for index, size in enumerate(LOCAL_VOCABS):
        features[size] = (
            train_matrix[:, offsets[index]:offsets[index + 1]],
            val_matrix[:, offsets[index]:offsets[index + 1]],
        )

    search_start = perf_counter()
    best = None
    best_key = None
    for size in LOCAL_VOCABS:
        train_features, val_features = features[size]
        result = search_classifiers(
            "local", f"sift-bovw-k{size}",
            {"vocab_size": size, "descriptor": "SIFT", "descriptor_dim": SIFT_DIM,
             "vocabulary_sampling": f"first {MAX_DESC_PER_IMAGE} descriptors per training image",
             "encoding": "nearest vocabulary centre, L1-normalised histogram",
             "empty_descriptor_handling": "all-zero histogram"},
            train_features, y_train, val_features, y_val, classes, logs,
        )
        key = (result["val_macro_f1"], result["val_accuracy"])
        if best is None or key > best_key:
            best_key = key
            best = result
            best["vocab_size"] = size
            best["centers"] = vocabularies[LOCAL_VOCABS.index(size)]
    search_seconds = perf_counter() - search_start
    return {
        "best": best, "feature_seconds": sampling_seconds + encoding_seconds,
        "sampling_seconds": sampling_seconds, "vocabulary_seconds": vocabulary_seconds,
        "encoding_seconds": encoding_seconds, "search_seconds": search_seconds,
        "training_seconds": sampling_seconds + vocabulary_seconds + encoding_seconds + search_seconds,
    }


# ---------------------------------------------------------------------------
# Frozen test benchmark
# ---------------------------------------------------------------------------


def benchmark(dataset, root, family, model, rows):
    """One warm-up pass and three timed passes; images are decoded outside the timer."""
    predictions = None
    elapsed = 0.0
    warmup_decode = 0.0
    total_start = perf_counter()
    cv2.setNumThreads(1)
    if family == "local":
        sift = cv2.SIFT_create()
    with threadpool_limits(limits=1):
        for pass_index in range(WARMUP_PASSES + TIMED_PASSES):
            timed = pass_index >= WARMUP_PASSES
            current = []
            for row in rows:
                decode_start = perf_counter()
                image = decode_image(root / row["path"])
                if not timed:
                    warmup_decode += perf_counter() - decode_start
                start = perf_counter()
                if family == "global":
                    vector = hsv_histogram(image, model["bins"])
                else:
                    descriptors = sift_descriptors(image, sift)
                    vector = encode_descriptors(descriptors, model["centers"])
                scaled = model["scaler"].transform(vector.reshape(1, -1))
                label = model["classifier"].predict(scaled)[0]
                if timed:
                    elapsed += perf_counter() - start
                current.append(str(label))
            if predictions is not None and predictions != current:
                raise RuntimeError("Online predictions changed between benchmark passes")
            predictions = current
            print(
                f"CPU test pass {pass_index + 1}/{WARMUP_PASSES + TIMED_PASSES}",
                flush=True,
            )
    total_seconds = perf_counter() - total_start
    timing = {
        "device": "cpu", "batch_size": 1, "warmup_passes": WARMUP_PASSES,
        "timed_passes": TIMED_PASSES, "timed_images": TIMED_PASSES * len(rows),
        "elapsed_seconds": float(elapsed),
    }
    details = {
        "benchmark_total_seconds": float(total_seconds),
        "warmup_decode_seconds": float(warmup_decode),
    }
    return predictions, timing, details


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def parameter_counts(scaler, classifier, centers=None, n_train=None, feature_dim=None):
    counts = {
        "standardizer_mean": int(scaler.mean_.size),
        "standardizer_scale": int(scaler.scale_.size),
    }
    if isinstance(classifier, KNeighborsClassifier):
        counts["reference_vectors"] = int(n_train * feature_dim)
        counts["reference_labels"] = int(n_train)
    elif isinstance(classifier, SVC):
        counts["support_vectors"] = int(classifier.support_vectors_.size)
        counts["dual_coefficients"] = int(classifier.dual_coef_.size)
        counts["intercepts"] = int(np.asarray(classifier.intercept_).size)
    else:
        counts["classifier_coefficients"] = int(classifier.coef_.size)
        counts["classifier_intercepts"] = int(np.asarray(classifier.intercept_).size)
    if centers is not None:
        counts = {"vocabulary_centers": int(centers.size), **counts}
    return counts


def classifier_optimizer(spec):
    if spec["classifier"] == "knn":
        return "none (k-nearest-neighbour voting, no fitted optimisation)"
    if spec["classifier"] == "rbf_svm":
        return "LIBSVM SMO for the RBF-kernel dual problem"
    return "lbfgs (LogisticRegression)"


def write_error_notes(path, dataset_name, family, classes, rows, predictions):
    mistakes = [
        (row["label"], prediction, row["path"])
        for row, prediction in zip(rows, predictions) if row["label"] != prediction
    ]
    counts = Counter((true, predicted) for true, predicted, _ in mistakes)
    lines = [f"# {dataset_name} {'全局颜色' if family == 'global' else '局部 SIFT/BoVW'}基线误差分析", ""]
    if not mistakes:
        lines.append("本次运行的测试样本全部分类正确。")
    else:
        lines.append(f"{len(rows)} 张测试图共有 {len(mistakes)} 张误分。")
        lines.append("")
        lines.append("误分最多的方向：")
        for (true, predicted), count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )[:5]:
            example = next(
                sample for sample_true, sample_pred, sample in mistakes
                if (sample_true, sample_pred) == (true, predicted)
            )
            lines.append(f"- {true} → {predicted} 共 {count} 张，样例 `{example}`。")
        lines.append("")
        if family == "global":
            lines.extend([
                "观察与可能成因：全局颜色直方图只统计色调、饱和度和明度的边缘分布，"
                "不保留纹理、形状和空间位置；颜色相近的类别（例如食物中相近的烹饪色或"
                "物体类别中相近的草地、天空背景）会被映射到相似的全局分布。",
            ])
        else:
            lines.extend([
                "观察与可能成因：BoVW 只保留视觉词的出现频数，丢弃了描述子的空间关系与"
                "几何布局；纹理平坦或背景杂乱的类别关键点少、直方图稀疏，纹理或局部"
                "形状相近的类别容易混淆。空描述子统一编码为零直方图，不产生 NaN，"
                "但这类样本对分类器没有区分信息。",
            ])
        lines.extend([
            "",
            "可验证的改进：固定同一训练/验证/测试划分，在验证集上比较增加空间分块或"
            "改用颜色矩/局部几何核等变体，并核对上述混淆对的误分数与各类召回率是否下降。",
        ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run(args, argv):
    dataset, digest = read_inputs(args)
    identity = {
        "schema_version": 1, "dataset": args.dataset, "family": args.family,
        "run_id": args.run_id, "seed": SEED,
    }
    destination = args.output_root / args.dataset / args.family / args.run_id
    if destination.exists():
        raise FileExistsError(destination)

    np.random.seed(SEED)
    logs = []
    if args.family == "global":
        result = fit_global(dataset, args, logs)
        best = result["best"]
        model = {
            "bins": best["bins"], "scaler": best["scaler"],
            "classifier": best["classifier"],
        }
        feature_parameters = {"bins": best["bins"], "color_space": "HSV"}
    else:
        result = fit_local(dataset, args, logs)
        best = result["best"]
        model = {
            "centers": best["centers"], "scaler": best["scaler"],
            "classifier": best["classifier"],
        }
        feature_parameters = {"vocab_size": best["vocab_size"], "descriptor": "SIFT"}

    rows = dataset["test"]
    predictions, timing, benchmark_details = benchmark(
        dataset, args.root, args.family, model, rows
    )

    feature_dim = len(best["scaler"].mean_)
    counts = parameter_counts(
        best["scaler"], best["classifier"], model.get("centers"),
        n_train=len(dataset["train"]), feature_dim=feature_dim,
    )
    model_params = int(sum(counts.values()))
    selection = {
        "selected_trial": best["trial_id"],
        "selected_hyperparameters": classifier_description(best["spec"]),
        "validation_accuracy": best["val_accuracy"],
        "validation_macro_f1": best["val_macro_f1"],
        "selection": "Validation macro-F1, then validation accuracy, then first logged candidate",
    }
    if args.family == "global":
        preprocessing = {
            "input": "decoded BGR image; RGB conversion and HSV conversion inside the timed region",
            "image_size": "original resolution, no resize",
            "histogram": "H (0-180), S and V (0-256), per-channel bins, concatenated and L1-normalised",
            "augmentation": None,
        }
        feature_hyperparameters = {
            "family": "hsv_hist", "bins": best["bins"],
            "candidate_bins": list(GLOBAL_BINS),
        }
        training_details = {
            "feature_extraction_seconds": result["feature_seconds"],
            "vocabulary_seconds": 0.0,
            "classifier_search_seconds": result["search_seconds"],
            "training_seconds": result["training_seconds"],
        }
        optimizer = classifier_optimizer(best["spec"])
        vocabulary = None
    else:
        preprocessing = {
            "input": "decoded BGR image; BGR->gray conversion and SIFT detection inside the timed region",
            "image_size": "original resolution, no resize",
            "descriptor": "SIFT (OpenCV cv2.SIFT_create defaults), 128 float32 dimensions",
            "vocabulary_sampling": f"first {MAX_DESC_PER_IMAGE} descriptors per training image, train split only",
            "encoding": "nearest vocabulary centre by squared Euclidean distance, L1-normalised histogram",
            "empty_descriptor_handling": "all-zero histogram (no NaN); zero vocabulary if train has no descriptors",
            "augmentation": None,
        }
        feature_hyperparameters = {
            "family": "sift_bovw", "vocab_size": best["vocab_size"],
            "candidate_vocab_sizes": list(LOCAL_VOCABS),
        }
        training_details = {
            "descriptor_sampling_seconds": result["sampling_seconds"],
            "vocabulary_seconds": result["vocabulary_seconds"],
            "feature_encoding_seconds": result["encoding_seconds"],
            "classifier_search_seconds": result["search_seconds"],
            "training_seconds": result["training_seconds"],
        }
        optimizer = classifier_optimizer(best["spec"])
        vocabulary = {
            "clusterer": "MiniBatchKMeans", "random_state": SEED, "n_init": 3,
            "max_iter": 100, "batch_size": 4096, "reassignment_ratio": 0.01,
            "centres": int(model["centers"].size), "sampling": "train split only",
        }

    metadata = {**identity, "manifest_sha256": digest}
    config = {
        **metadata,
        "smoke": args.smoke,
        "command": shlex.join(["python", "experiments/pj2_baselines.py", *argv]),
        "hyperparameters": {
            **feature_hyperparameters,
            "preprocessing": preprocessing,
            "image_size": preprocessing["image_size"],
            "augmentation": None,
            "batch_size": 1,
            "pretrained": None,
            "pretrained_weights": None,
            "vocabulary": vocabulary,
            "candidate_classifiers": [
                classifier_description(spec) for spec in CLASSIFIER_SPECS
            ],
            "selected": selection,
            "inference_parameter_counts": counts,
            "trainable_parameters": model_params,
            "selected_feature_dim": feature_dim,
            "parameter_count_scope": (
                "preprocessing has no fitted scalars; StandardScaler mean and scale; "
                "fitted classifier parameters (for kNN the stored reference vectors and "
                "labels, for the RBF SVM the support vectors, dual coefficients and "
                "intercepts, for logistic regression coefficients and intercepts)"
                + ("; BoVW vocabulary centres" if args.family == "local" else "")
                + "; optimizer state and training caches excluded"
            ),
        },
        "training": {
            "device": "cpu",
            "feature_extraction_workers": args.workers,
            "benchmark_threads": 1,
            "opencv_threads": 1,
            "samples": {split: len(dataset[split]) for split in ("train", "val", "test")},
            **training_details,
            "benchmark_total_seconds": benchmark_details["benchmark_total_seconds"],
            "batch_size": 1,
            "epochs": 1,
            "optimizer": optimizer,
            "selection": selection["selection"],
            "random_seeds": {
                "python": SEED, "numpy": SEED, "kmeans": SEED,
                "classifier_random_state": SEED,
            },
            "deterministic": True,
            "disk_and_decode_outside_timer": True,
        },
        "environment": environment(),
    }
    prediction = {
        **metadata, "split": "test", "classes": dataset["classes"],
        "paths": [row["path"] for row in rows], "y_pred": predictions,
        "model_params": model_params, "timing": timing,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{args.run_id}-", dir=destination.parent) as staging:
        output = Path(staging) / "run"
        output.mkdir()
        write_json(output / "config.json", config)
        write_json(output / "pred.json", prediction)
        with (output / "train.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for row in logs:
                record = {
                    **identity,
                    "trial_id": row["trial_id"], "stage": row["stage"], "step": row["step"],
                    "elapsed_seconds": row["elapsed_seconds"], "loss": row["loss"],
                    "accuracy": row["accuracy"], "macro_f1": row["macro_f1"],
                    "hyperparameters": row["hyperparameters"],
                }
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        subprocess_run = [
            sys.executable, str(REPO / "src/evaluate.py"),
            "--manifest", str(args.manifest.resolve()),
            "--pred", str((output / "pred.json").resolve()),
            "--output-dir", str(output.resolve()),
        ]
        completed = subprocess.run(subprocess_run, cwd=REPO)
        if completed.returncode != 0:
            raise RuntimeError("src/evaluate.py failed")
        for filename in ("metrics.csv", "confusion.csv"):
            csv_path = output / filename
            csv_path.write_bytes(csv_path.read_bytes().replace(b"\r\n", b"\n"))
        write_error_notes(
            output / "error_notes.md", args.dataset, args.family, dataset["classes"],
            rows, predictions,
        )
        output.rename(destination)
    print(f"-> {destination}  model_params={model_params}", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", choices=DATASET_COUNTS, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.run_id is None:
        args.run_id = "hsv-hist" if args.family == "global" else "sift-bovw"
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", args.run_id):
        parser.error("invalid --run-id")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.smoke and args.output_root == Path("outputs/runs"):
        parser.error("smoke outputs require an independent --output-root")
    run(args, sys.argv[1:])


if __name__ == "__main__":
    main()
