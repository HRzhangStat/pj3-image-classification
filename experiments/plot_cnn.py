"""Plot one CNN run from its saved configuration and epoch log."""
import argparse
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


def plot_curves(run_dir):
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    best = config["training"]["best_epoch"]
    rows = [json.loads(line) for line in
            (run_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    if len({row["trial_id"] for row in rows}) != 1:
        raise ValueError("Expected exactly one CNN training trial")
    series = {"train": {}, "val": {}}
    for row in rows:
        records = series[row["stage"]]
        if row["step"] in records:
            raise ValueError("Duplicate epoch in training log")
        records[row["step"]] = row
    epochs = sorted(series["val"])
    if set(epochs) != set(series["train"]) or best not in epochs:
        raise ValueError("Missing training, validation or selected epoch")

    fig = Figure(figsize=(11, 3.65), dpi=220)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.73, bottom=0.17, wspace=0.32)
    dataset = {"food101": "Food-101 (6 classes)", "imagenette": "Imagenette"}
    fig.text(0.065, 0.91, dataset[config["dataset"]], weight="bold", fontsize=15)
    metrics = [("loss", "Loss"), ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]
    styles = [("train", "Train", "#24649A", "o", "-"),
              ("val", "Validation", "#B54814", "s", "--")]
    for ax, (key, title) in zip(axes, metrics):
        ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE4EA", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#AEBBC8")
        ax.tick_params(labelsize=9, length=0, pad=5, colors="#37475C")
        ax.set_xlabel("Epoch", fontsize=10, labelpad=6)
        if len(epochs) <= 10:
            ax.set_xticks(epochs)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.set_xlim(epochs[0] - 0.35, epochs[-1] + 0.35)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for stage, label, color, marker, line in styles:
            values = [series[stage][epoch][key] for epoch in epochs]
            ax.plot(epochs, values, color=color, marker=marker, linestyle=line,
                    markersize=4, linewidth=1.8, label=label)
        ax.margins(y=0.12)
        ax.axvline(best, color="#526175", linestyle=":", linewidth=1.3, zorder=1,
                   label=f"Selected epoch {best}")
        ax.scatter(best, series["val"][best][key], s=95, facecolors="none",
                   edgecolors="#526175", linewidths=1.25, zorder=3)

    low = max(0, min(ax.get_ylim()[0] for ax in axes[1:]))
    high = min(1, max(ax.get_ylim()[1] for ax in axes[1:]))
    for ax in axes[1:]:
        ax.set_ylim(low, high)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False,
               loc="upper right", bbox_to_anchor=(0.99, 0.995), fontsize=10)
    fig.savefig(run_dir / "training_curves.png", facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    plot_curves(parser.parse_args().run_dir)
