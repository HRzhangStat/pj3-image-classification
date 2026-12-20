"""Collect package B baseline runs into report-ready tables.

Reads the four selected runs under outputs/runs/<dataset>/{global,local}/<run_id>/
and writes candidate validation results and selected test metrics to
outputs/baselines/.  All numbers come from the run artifacts; nothing is typed in.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
DATASETS = ("food101", "imagenette")
FAMILIES = ("global", "local")
RUN_IDS = {"global": "hsv-hist", "local": "sift-bovw"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def feature_columns(hyperparameters):
    family = hyperparameters.get("feature_family") or hyperparameters.get("family")
    if family == "hsv_hist":
        return {"feature": "hsv_hist", "bins": hyperparameters.get("bins"), "vocab": None}
    return {"feature": "sift_bovw", "bins": None, "vocab": hyperparameters.get("vocab_size")}


def collect(runs_root, out_dir):
    validation_rows, test_rows, summary_rows = [], [], []
    configs = {}
    for dataset in DATASETS:
        for family in FAMILIES:
            run_id = RUN_IDS[family]
            run = runs_root / dataset / family / run_id
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            configs[(dataset, family)] = config
            logs = read_jsonl(run / "train.jsonl")
            selected = config["hyperparameters"]["selected"]["selected_trial"]
            for row in logs:
                if row["stage"] != "val":
                    continue
                params = row["hyperparameters"]
                columns = feature_columns(params)
                validation_rows.append({
                    "dataset": dataset, "family": family, "run_id": run_id,
                    "trial_id": row["trial_id"], "feature": columns["feature"],
                    "bins": columns["bins"], "vocab": columns["vocab"],
                    "classifier": params.get("classifier"),
                    "C": params.get("C"), "n_neighbors": params.get("n_neighbors"),
                    "validation_accuracy": row["accuracy"],
                    "validation_macro_f1": row["macro_f1"],
                    "selected": row["trial_id"] == selected,
                })
            with (run / "metrics.csv").open(encoding="utf-8", newline="") as stream:
                metrics, = csv.DictReader(stream)
            params = config["hyperparameters"]["selected"]["selected_hyperparameters"]
            columns = feature_columns(config["hyperparameters"])
            test_rows.append({**metrics, "feature": columns["feature"],
                              "bins": columns["bins"], "vocab": columns["vocab"],
                              "classifier": params.get("classifier"), "C": params.get("C"),
                              "n_neighbors": params.get("n_neighbors"),
                              "validation_macro_f1":
                                  config["hyperparameters"]["selected"]["validation_macro_f1"]})
            summary_rows.append({
                "dataset": dataset, "family": family, "run_id": run_id,
                "feature": columns["feature"],
                "selected_trial": selected,
                "validation_macro_f1":
                    config["hyperparameters"]["selected"]["validation_macro_f1"],
                "selected_feature_dim": config["hyperparameters"].get("selected_feature_dim"),
                "model_params": metrics["model_params"],
                "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                "images_per_second": metrics["images_per_second"],
            })

    out_dir.mkdir(parents=True, exist_ok=True)

    def write(name, rows, fields):
        with (out_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()

    write("validation_results.csv", validation_rows, [
        "dataset", "family", "run_id", "trial_id", "feature", "bins", "vocab",
        "classifier", "C", "n_neighbors", "validation_accuracy", "validation_macro_f1",
        "selected",
    ])
    write("test_metrics.csv", test_rows, [
        "dataset", "family", "run_id", "split", "seed", "manifest_sha256", "n_test",
        "accuracy", "macro_f1", "images_per_second", "model_params", "device",
        "batch_size", "warmup_passes", "timed_passes", "timed_images", "elapsed_seconds",
        "feature", "bins", "vocab", "classifier", "C", "n_neighbors",
        "validation_macro_f1",
    ])
    write("summary.csv", summary_rows, list(summary_rows[0]))
    write_markdown(out_dir / "results.md", validation_rows, test_rows, configs, runs_root)
    return validation_rows, summary_rows


def write_markdown(path, validation_rows, test_rows, configs, runs_root):
    dataset_names = {"food101": "Food-101 六类", "imagenette": "Imagenette 320"}
    family_names = {"global": "全局 HSV 直方图", "local": "局部 SIFT/BoVW"}
    lines = [
        "# PJ2 基线统一口径结果（B 包）",
        "",
        "所有数字由 `experiments/collect_baselines.py` 从运行目录汇总生成，未手工抄写。",
        "主表采用 A 的统一清单；需要学习的标准化与 BoVW 词典只用训练集拟合，"
        "表示与分类器配置按验证集 Macro-F1 选择，锁定后只在测试集评估一次。",
        "",
        "## 选定配置与测试结果",
        "",
        "| 数据集 | 基线 | 运行名 | 选中配置 | 验证 Macro-F1 | Accuracy | Macro-F1 | CPU 图/秒 | 参数量 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in test_rows:
        dataset = row["dataset"]
        family = row["family"]
        config = configs[(dataset, family)]
        selected = config["hyperparameters"]["selected"]["selected_trial"]
        lines.append(
            f"| {dataset_names[dataset]} | {family_names[family]} | `{row['run_id']}` | "
            f"`{selected}` | {float(row['validation_macro_f1']) * 100:.2f}% | "
            f"{float(row['accuracy']) * 100:.2f}% | {float(row['macro_f1']) * 100:.2f}% | "
            f"{float(row['images_per_second']):.2f} | {int(row['model_params']):,} |"
        )
    lines.extend([
        "",
        "计时口径：同一台 CPU、单线程、batch 1，完整测试集预热 1 遍后计时 3 遍，"
        "从已解码图像计至选类（含颜色转换/灰度化、特征计算、标准化和选类）；"
        "磁盘读取、解码、模型加载和词典拟合在计时之外。",
        "",
        "## 验证集：特征表示的影响",
        "",
        "每个单元格为该特征配置下 6 种分类器中最高的验证 Macro-F1。",
        "",
        "| 数据集 | 基线 | 候选 | 验证 Macro-F1 | 选中 |",
        "|---|---|---|---:|---|",
    ])
    for dataset in DATASETS:
        for family in FAMILIES:
            rows = [r for r in validation_rows
                    if r["dataset"] == dataset and r["family"] == family]
            keys = []
            for row in rows:
                key = (row["feature"], row["bins"], row["vocab"])
                if key not in keys:
                    keys.append(key)
            for key in keys:
                group = [r for r in rows if (r["feature"], r["bins"], r["vocab"]) == key]
                best = max(group, key=lambda r: (float(r["validation_macro_f1"]),
                                                float(r["validation_accuracy"])))
                label = (f"bins={key[1]}" if family == "global" else f"K={key[2]}")
                lines.append(
                    f"| {dataset_names[dataset]} | {family_names[family]} | {label} | "
                    f"{float(best['validation_macro_f1']) * 100:.2f}% | "
                    f"{'是' if best['selected'] in (True, 'True') else '否'} |"
                )
    lines.extend([
        "",
        "## 验证集：分类器家族的最优验证 Macro-F1",
        "",
        "每个单元格为该分类器家族在全部特征配置中的最高验证 Macro-F1。",
        "",
        "| 数据集 | 基线 | kNN (k=5) | RBF SVM | 逻辑回归 |",
        "|---|---|---:|---:|---:|",
    ])
    classifier_names = {
        "knn": "knn", "rbf_svm": "rbf_svm", "logistic_regression": "logistic_regression",
    }
    for dataset in DATASETS:
        for family in FAMILIES:
            rows = [r for r in validation_rows
                    if r["dataset"] == dataset and r["family"] == family]
            cells = []
            for name in ("knn", "rbf_svm", "logistic_regression"):
                group = [r for r in rows if r["classifier"] == name]
                cells.append(
                    f"{max(float(r['validation_macro_f1']) for r in group) * 100:.2f}%"
                )
            lines.append(
                f"| {dataset_names[dataset]} | {family_names[family]} | " + " | ".join(cells) + " |"
            )
    lines.extend([
        "",
        "## 训练与选择耗时",
        "",
        "| 数据集 | 基线 | 特征提取 | 词典拟合 | 分类器搜索 | 合计 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for dataset in DATASETS:
        for family in FAMILIES:
            training = configs[(dataset, family)]["training"]
            feature_seconds = training.get("feature_extraction_seconds")
            if feature_seconds is None:
                feature_seconds = (
                    training.get("descriptor_sampling_seconds", 0.0)
                    + training.get("feature_encoding_seconds", 0.0)
                )
            lines.append(
                f"| {dataset_names[dataset]} | {family_names[family]} | "
                f"{feature_seconds:.1f} s | "
                f"{training.get('vocabulary_seconds', 0.0):.1f} s | "
                f"{training.get('classifier_search_seconds', 0.0):.1f} s | "
                f"{training.get('training_seconds', 0.0):.1f} s |"
            )
    lines.extend([
        "",
        "局部基线的“特征提取”包含描述子采样（首 50 个/训练图）与训练/验证集全部图像的编码耗时，",
        "分类器搜索包含 3 个词表 × 6 个分类器的拟合与验证评估。环境与逐候选记录分别在",
        "各运行的 `config.json` 与 `train.jsonl`。",
        "",
        "## 主要易混类别",
        "",
        "| 数据集 | 基线 | 真实类 → 预测类（前 3） |",
        "|---|---|---|",
    ])
    for dataset in DATASETS:
        for family in FAMILIES:
            run = runs_root / dataset / family / RUN_IDS[family]
            counts = Counter()
            with (run / "errors.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        error = json.loads(line)
                        counts[(error["true_label"], error["pred_label"])] += 1
            top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:3]
            text = "、".join(f"{true} → {predicted}（{count}）"
                            for (true, predicted), count in top) or "无"
            lines.append(
                f"| {dataset_names[dataset]} | {family_names[family]} | {text} |"
            )
    first_config = configs[(DATASETS[0], FAMILIES[0])]
    packages = first_config["environment"]["packages"]
    lines.extend([
        "",
        "## 复现",
        "",
        f"清单 SHA-256：`{first_config['manifest_sha256']}`；主种子 42。"
        f"环境：Intel i5-14600K、Python {first_config['environment']['python']}、"
        f"NumPy {packages['numpy']}、scikit-learn {packages['scikit-learn']}、"
        f"OpenCV {packages['opencv-python-headless']}。",
        "",
        "```bash",
        "for dataset in food101 imagenette; do",
        "    python experiments/pj2_baselines.py --dataset \"$dataset\" --family global --workers 4",
        "    python experiments/pj2_baselines.py --dataset \"$dataset\" --family local --workers 4",
        "done",
        "python experiments/collect_baselines.py",
        "```",
        "",
        "运行产物位于 `outputs/runs/<dataset>/{global,local}/<run_id>/`，"
        "包含 `config.json`、`pred.json`、`train.jsonl`、`metrics.csv`、`confusion.csv`、"
        "`errors.jsonl` 与 `error_notes.md`。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=REPO / "outputs/runs")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs/baselines")
    args = parser.parse_args()
    validation_rows, summary_rows = collect(args.runs_root, args.out_dir)
    print(f"trials={len(validation_rows)} runs={len(summary_rows)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
