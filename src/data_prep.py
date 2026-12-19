"""Build the shared manifest from the PJ2 train and test splits."""
import argparse
import csv
import hashlib
import statistics
from collections import Counter
from collections import defaultdict
import json
from pathlib import Path
import random


SEED = 42
PJ2_SPLIT_COUNTS = {"food101": (4500, 1500), "imagenette": (9469, 3925)}


def write_split(classes, official_train, test):
    grouped = defaultdict(list)
    for row in official_train:
        grouped[row["label"]].append(row)
    train, val = [], []
    rng = random.Random(SEED)
    for label in classes:
        rows = sorted(grouped[label], key=lambda row: row["path"])
        if len(rows) < 2:
            raise ValueError(f"官方训练集类别 {label} 少于两张")
        rng.shuffle(rows)
        count = max(1, len(rows) // 10)
        val.extend(rows[:count])
        train.extend(rows[count:])
    return {
        "classes": classes,
        "train": sorted(train, key=lambda row: row["path"]),
        "val": sorted(val, key=lambda row: row["path"]),
        "test": test,
    }


def load_real(root, pj2_manifest, datasets):
    if pj2_manifest is None:
        raise ValueError("准备 PJ2 划分时请传入 --pj2-manifest")
    pj2 = json.loads(pj2_manifest.read_text(encoding="utf-8"))["datasets"]
    output = {}
    for name in datasets:
        dataset = pj2[name]
        classes = dataset["classes"]
        train, test = dataset["train"], dataset["test"]
        if (len(train), len(test)) != PJ2_SPLIT_COUNTS[name]:
            raise ValueError(f"{name} 必须沿用 PJ2 的完整训练和测试划分")
        rows = train + test
        paths = [row["path"] for row in rows]
        if len(set(paths)) != len(paths) or any(
            not Path(path).is_relative_to("data/raw")
            or ".." in Path(path).parts
            or not (root / path).is_file()
            for path in paths
        ):
            raise ValueError(f"{name} 有重复路径、路径不合规或缺失图像")
        if {row["label"] for row in train} != set(classes) or {
            row["label"] for row in test
        } != set(classes):
            raise ValueError(f"{name} 类别与清单不一致")
        output[name] = write_split(classes, train, test)
    return output


def make_smoke(root):
    classes = ["dark", "light"]
    train, test = [], []
    directory = root / "data/raw/synthetic"
    directory.mkdir(parents=True, exist_ok=True)
    for label, value in zip(classes, [24, 224]):
        for index in range(12):
            path = directory / f"{label}-{index:02d}.pgm"
            path.write_bytes(b"P5\n2 2\n255\n" + bytes([value]) * 4)
            row = {"path": path.relative_to(root).as_posix(), "label": label}
            (train if index < 10 else test).append(row)
    fixture = write_split(classes, train, test)
    return {name: fixture for name in PJ2_SPLIT_COUNTS}


def audit_and_summarize(root, manifest, output_dir, pj2_manifest=None):
    """Decode all images and record reproducible split and image-quality evidence."""
    from PIL import Image

    raw = manifest.read_bytes()
    document = json.loads(raw)
    source = json.loads(pj2_manifest.read_bytes())["datasets"] if pj2_manifest else None
    split_rows, size_rows, anomalies = [], [], []
    for name, dataset in document["datasets"].items():
        classes = dataset["classes"]
        if len(set(classes)) != len(classes):
            raise ValueError(f"{name}: 类别重复")
        partitions = [{row["path"] for row in dataset[key]} for key in ("train", "val", "test")]
        if any(partitions[i] & partitions[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError(f"{name}: 分区路径交集")
        if source:
            original = source[name]
            if dataset["classes"] != original["classes"] or dataset["test"] != original["test"]:
                raise ValueError(f"{name}: PJ2 测试集或类序发生变化")
            identity = lambda rows: sorted((r["path"], r["label"]) for r in rows)
            if identity(dataset["train"] + dataset["val"]) != identity(original["train"]):
                raise ValueError(f"{name}: 训练与验证并集不等于 PJ2 训练集")
        for split in ("train", "val", "test"):
            rows = dataset[split]
            if len({r["path"] for r in rows}) != len(rows):
                raise ValueError(f"{name}/{split}: 重复路径")
            counts = Counter(r["label"] for r in rows)
            widths, heights, modes = [], [], Counter()
            broken = 0
            for label in classes:
                split_rows.append([name, split, label, counts[label]])
            for row in rows:
                try:
                    with Image.open(root / row["path"]) as im:
                        im.verify()
                    with Image.open(root / row["path"]) as im:
                        im.load()
                        w, h = im.size
                        if w <= 0 or h <= 0:
                            raise ValueError("无效尺寸")
                        widths.append(w)
                        heights.append(h)
                        modes[im.mode] += 1
                        if im.mode != "RGB":
                            anomalies.append([name, split, row["path"], "non_rgb", im.mode])
                except (OSError, ValueError, SyntaxError) as exc:
                    broken += 1
                    anomalies.append([name, split, row["path"], "decode_error", str(exc)])
            summary = lambda values: [min(values), statistics.median(values), max(values)] if values else [None] * 3
            size_rows.append([name, split, len(rows), len(widths), broken,
                              *summary(widths), *summary(heights), json.dumps(dict(modes), sort_keys=True)])
    output_dir.mkdir(parents=True, exist_ok=True)
    def write_csv(name, headers, rows):
        with (output_dir / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(rows)
    write_csv("split_summary.csv", ["dataset", "split", "label", "count"], split_rows)
    write_csv("size_summary.csv", ["dataset", "split", "count", "decoded", "decode_errors",
              "width_min", "width_median", "width_max", "height_min", "height_median", "height_max", "modes"], size_rows)
    write_csv("anomalies.csv", ["dataset", "split", "path", "kind", "detail"], anomalies)
    digest = hashlib.sha256(raw).hexdigest()
    (output_dir / "manifest.sha256").write_text(digest + "\n", encoding="utf-8")
    broken_count = sum(row[4] for row in size_rows)
    source_digest = hashlib.sha256(pj2_manifest.read_bytes()).hexdigest() if pj2_manifest else "合成数据"
    notes = f"""# 数据划分与质量核查

数据沿用 PJ2 的 Food-101 课程六类和 Imagenette 320；不重新划分测试集。
清单为 {'合成测试' if document['smoke'] else '正式数据'}，种子为 42。
按 classes 顺序逐类处理，类内路径排序后使用同一个 random.Random(42) 洗牌，
每类取 max(1, n // 10) 张验证，其余训练；最终训练、验证各按路径排序。
测试集的路径、标签及顺序保持不变。三个分区无路径交集，各分区无重复路径，
训练与验证的带标签样本并集已与 PJ2 训练集逐项核对。

PJ2 清单 SHA-256：{source_digest}

PJ3 清单 SHA-256：{digest}

逐张执行 Pillow verify 和 load，损坏或无法解码图片 {broken_count} 张，
非 RGB 图片 {len(anomalies) - broken_count} 张，详见 anomalies.csv。
所有样本原样保留，没有删除或替换图片。建议各模型在读取非 RGB 图片时统一转 RGB，
尺寸缩放和归一化由各模型执行；任何需要拟合的预处理仅使用训练集。
尺寸统计只包含成功解码的图像；宽高单位为像素。

统计见 split_summary.csv 与 size_summary.csv。原图和正式清单留本地。
复现：bash scripts/prepare_data.sh --pj2-manifest <PJ2目录>/data/manifest.json
"""
    (output_dir / "notes.md").write_text(notes, encoding="utf-8")
    if broken_count:
        raise ValueError("发现无法解码图片，详见 anomalies.csv；正式清单需处理后再交接")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pj2-manifest", type=Path)
    parser.add_argument("--datasets", nargs="+",
                        choices=tuple(PJ2_SPLIT_COUNTS), default=tuple(PJ2_SPLIT_COUNTS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stats-dir", type=Path, help="生成图像核查与统计（需要 Pillow）")
    args = parser.parse_args()
    if args.smoke and args.root.resolve() == Path(".").resolve():
        parser.error("冒烟数据需要独立的 --root")
    datasets = make_smoke(args.root) if args.smoke else load_real(
        args.root, args.pj2_manifest, args.datasets
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema_version": 1, "seed": SEED, "val_fraction": 0.1,
        "smoke": args.smoke, "datasets": datasets,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.stats_dir:
        audit_and_summarize(args.root, args.output, args.stats_dir, args.pj2_manifest)
    for name, dataset in datasets.items():
        print(name, *(f"{split}={len(dataset[split])}" for split in ("train", "val", "test")))


if __name__ == "__main__":
    main()
