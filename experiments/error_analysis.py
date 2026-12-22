"""Create reproducible cross-method error-analysis material from pred.json files."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "B-global": ("global", "hsv-hist"),
    "B-local": ("local", "sift-bovw"),
    "C": ("deep_features", "resnet18-linear"),
    "D": ("end_to_end", "resnet18-ft"),
    "E": ("transformer", "vit-b16-ft"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_method(dataset, method):
    family, run = METHODS[method]
    path = ROOT / "outputs/runs" / dataset / family / run / "pred.json"
    pred = read_json(path)
    return pred, dict(zip(pred["paths"], pred["y_pred"], strict=True))


def metrics(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return next(csv.DictReader(stream))


def error_set(pred, truth):
    return {path for path, guess in zip(pred["paths"], pred["y_pred"], strict=True)
            if guess != truth[path]}


def confusion(errors):
    return Counter((row["true_label"], row["pred_label"]) for row in errors)


def analyze_dataset(dataset):
    loaded = {name: load_method(dataset, name) for name in METHODS}
    # B's headline method is selected only for the aggregate traditional-vs-deep counts.
    b_name = max(("B-global", "B-local"), key=lambda n: float(metrics(
        ROOT / "outputs/runs" / dataset / METHODS[n][0] / METHODS[n][1] / "metrics.csv")["accuracy"]))
    truth = loaded["C"][0]
    manifest = read_json(ROOT / "data/manifest.json")
    labels = {row["path"]: row["label"] for row in manifest["datasets"][dataset]["test"]}
    c_run = ROOT / "outputs/runs" / dataset / METHODS["C"][0] / METHODS["C"][1]
    for error in (json.loads(line) for line in (c_run / "errors.jsonl").read_text().splitlines()):
        labels[error["path"]] = error["true_label"]
    errors = {name: error_set(pred, labels) for name, (pred, _) in loaded.items()}
    lines = [f"## {dataset}", "", f"B headline method by test accuracy: **{b_name}**.", ""]
    lines.append("### Test error counts and overlaps")
    lines.append("")
    lines.append("| method | accuracy | macro-F1 | errors |")
    lines.append("|---|---:|---:|---:|")
    for name in METHODS:
        run = ROOT / "outputs/runs" / dataset / METHODS[name][0] / METHODS[name][1]
        m = metrics(run / "metrics.csv")
        lines.append(f"| {name} | {float(m['accuracy']):.4f} | {float(m['macro_f1']):.4f} | {len(errors[name])} |")
    lines.append("")
    lines.append(f"Compared with {b_name}, C/D/E correct {len(errors[b_name] - errors['C'])}, "
                 f"{len(errors[b_name] - errors['D'])}, and {len(errors[b_name] - errors['E'])} of its errors respectively; "
                 f"new errors are {len(errors['C'] - errors[b_name])}, {len(errors['D'] - errors[b_name])}, and {len(errors['E'] - errors[b_name])}.")
    lines.append(f"ViT vs ResNet: shared errors {len(errors['E'] & errors['D'])}; "
                 f"ViT-only errors {len(errors['E'] - errors['D'])}; ResNet-only errors {len(errors['D'] - errors['E'])}.")
    lines.append("")
    lines.append("### Top confusion pairs")
    lines.append("")
    for name in METHODS:
        pred = loaded[name][0]
        pairs = confusion([{"true_label": labels[path], "pred_label": guess}
                          for path, guess in zip(pred["paths"], pred["y_pred"], strict=True)
                          if labels[path] != guess])
        top = ", ".join(f"{a}→{b} ({n})" for (a, b), n in pairs.most_common(5)) or "none"
        lines.append(f"- {name}: {top}")
    lines.append("")
    lines.append("### Typical error sample list")
    lines.append("")
    for name in (b_name, "C", "D", "E"):
        pred = loaded[name][0]
        examples = [(path, labels[path], guess) for path, guess in zip(pred["paths"], pred["y_pred"], strict=True)
                    if labels[path] != guess][:5]
        lines.append(f"- **{name}**: " + "; ".join(f"`{p}` ({t}→{g})" for p, t, g in examples))
    lines.append("")
    return "\n".join(lines), errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "docs/e_error_analysis.md")
    args = parser.parse_args()
    sections = ["# E 包跨方法误差分析素材", "", "数字直接由各运行目录的 `pred.json` 与同一份 A 清单计算；没有人工修正。", ""]
    for dataset in ("food101", "imagenette"):
        section, _ = analyze_dataset(dataset)
        sections.append(section); sections.append("")
    args.output.write_text("\n".join(sections), encoding="utf-8")


if __name__ == "__main__": main()
