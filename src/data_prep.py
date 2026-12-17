"""Build the shared manifest from PJ2 and prepared Fashion-MNIST files."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random


SEED = 42
FASHION_CLASSES = [
    "t-shirt_top", "trouser", "pullover", "dress", "coat",
    "sandal", "shirt", "sneaker", "bag", "ankle_boot",
]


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


def fashion_records(root, split):
    base = Path("data/raw/fashion-mnist") / split
    return [
        {"path": path.relative_to(root).as_posix(), "label": label}
        for label in FASHION_CLASSES
        for path in sorted((root / base / label).glob("*.png"))
    ]


def load_real(root, pj2_manifest, datasets):
    output = {}
    pj2 = {}
    if {"food101", "imagenette"}.intersection(datasets):
        if pj2_manifest is None:
            raise ValueError("使用 Food-101 或 Imagenette 时请传入 --pj2-manifest")
        pj2 = json.loads(pj2_manifest.read_text(encoding="utf-8"))["datasets"]

    for name in datasets:
        if name == "fashion_mnist":
            classes = FASHION_CLASSES
            train = fashion_records(root, "train")
            test = fashion_records(root, "test")
            if (len(train), len(test)) != (60000, 10000):
                raise ValueError("Fashion-MNIST 应有 60000 张官方训练图和 10000 张官方测试图")
        else:
            dataset = pj2[name]
            classes = dataset["classes"]
            train, test = dataset["train"], dataset["test"]
            expected = {"food101": (4500, 1500), "imagenette": (9469, 3925)}[name]
            if (len(train), len(test)) != expected:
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
    return {name: fixture for name in ("fashion_mnist", "food101", "imagenette")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pj2-manifest", type=Path)
    parser.add_argument("--datasets", nargs="+",
                        choices=["fashion_mnist", "food101", "imagenette"],
                        default=["fashion_mnist", "food101", "imagenette"])
    parser.add_argument("--smoke", action="store_true")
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
    for name, dataset in datasets.items():
        print(name, *(f"{split}={len(dataset[split])}" for split in ("train", "val", "test")))


if __name__ == "__main__":
    main()
