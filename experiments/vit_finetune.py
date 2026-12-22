"""Package E: end-to-end fine-tuning of ImageNet ViT-B/16 on A's splits.

The published run lives under ``.../<dataset>/transformer/vit-b16-ft``. Its
metadata keeps ``family=end_to_end`` so the unchanged shared evaluator accepts
the run exactly like D's CNN run.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import ViT_B_16_Weights, vit_b_16

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifest.json"
WEIGHTS = ViT_B_16_Weights.IMAGENET1K_V1
SEED = 42
RUN = "vit-b16-ft"
SIZES = {"food101": (4050, 450, 1500), "imagenette": (8525, 944, 3925)}
EPOCHS = 10
BATCH = 32
HEAD_WARMUP_EPOCHS = 1
BACKBONE_LR = 0.00002
HEAD_LR = 0.0002
DECAY = 0.05
SMOOTHING = 0.05


def load_split(name):
    raw = MANIFEST.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != (ROOT / "outputs/data/manifest.sha256").read_text().strip():
        raise ValueError("Unexpected manifest SHA-256. Use the data-v1 release.")
    data = json.loads(raw)
    split = data["datasets"][name]
    if (data["schema_version"] != 1 or data["smoke"] or data["seed"] != SEED
            or tuple(len(split[s]) for s in ("train", "val", "test")) != SIZES[name]):
        raise ValueError("Expected A's official v1 split with seed 42")
    return split, dict(schema_version=1, dataset=name, seed=SEED,
                       family="end_to_end", run_id=RUN, manifest_sha256=digest)


class Images(Dataset):
    def __init__(self, split, stage):
        self.rows = split[stage]
        self.indices = {label: i for i, label in enumerate(split["classes"])}
        eval_transform = WEIGHTS.transforms()
        self.transform = eval_transform
        if stage == "train":
            self.transform = T.Compose([
                T.RandomResizedCrop(224, scale=(0.65, 1.0), antialias=True),
                T.RandomHorizontalFlip(), T.ToTensor(),
                T.Normalize(eval_transform.mean, eval_transform.std),
            ])

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / row["path"]) as image:
            return self.transform(image.convert("RGB")), self.indices[row["label"]]

    def __len__(self):
        return len(self.rows)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def scores_from_logits(logits, targets, n):
    codes = (targets * n + logits.argmax(1)).cpu()
    cm = torch.bincount(codes, minlength=n * n).reshape(n, n)
    f1 = 2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return dict(accuracy=cm.diag().sum().item() / len(targets), macro_f1=f1.mean().item())


def run_epoch(model, loader, criterion, device, optimizer, amp):
    training = optimizer is not None
    model.train(training)
    n = model.heads.head.out_features
    total_loss, logits_all, targets_all = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16,
                                enabled=amp and training):
                logits, loss = model(x), None
                loss = criterion(logits, y)
            if training:
                loss.backward(); optimizer.step()
            total_loss += loss.detach().item() * len(y)
            logits_all.append(logits.detach().float().cpu()); targets_all.append(y.detach().cpu())
    logits, targets = torch.cat(logits_all), torch.cat(targets_all)
    result = scores_from_logits(logits, targets, n)
    result["loss"] = total_loss / len(targets)
    return result


def fit(model, split, identity, device, workers, run, checkpoint, epochs):
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    train = DataLoader(Images(split, "train"), batch_size=BATCH, shuffle=True,
                       generator=torch.Generator().manual_seed(SEED), worker_init_fn=seed_worker,
                       num_workers=workers, persistent_workers=workers > 0,
                       pin_memory=device.type == "cuda")
    val = DataLoader(Images(split, "val"), batch_size=BATCH, shuffle=False,
                     num_workers=workers, persistent_workers=workers > 0,
                     pin_memory=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=SMOOTHING)
    body = [p for name, p in model.named_parameters() if not name.startswith("heads.")]
    model.requires_grad_(False); model.heads.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.heads.parameters(), lr=HEAD_LR, weight_decay=DECAY)
    scheduler = None; best = None; selected = None
    with (run / "train.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            if epoch == HEAD_WARMUP_EPOCHS + 1:
                model.requires_grad_(True)
                optimizer = torch.optim.AdamW([
                    {"params": body, "lr": BACKBONE_LR},
                    {"params": model.heads.parameters(), "lr": HEAD_LR}], weight_decay=DECAY)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, epochs - HEAD_WARMUP_EPOCHS))
            phase = "head" if epoch <= HEAD_WARMUP_EPOCHS else "full"
            hp = dict(phase=phase, batch_size=BATCH,
                      backbone_lr=0.0 if phase == "head" else optimizer.param_groups[0]["lr"],
                      head_lr=optimizer.param_groups[-1]["lr"], weight_decay=DECAY,
                      label_smoothing=SMOOTHING)
            for stage, loader in (("train", train), ("val", val)):
                result = run_epoch(model, loader, criterion, device,
                                   optimizer if stage == "train" else None, amp)
                row = dict(**identity, trial_id="head-then-full", stage=stage, step=epoch,
                           elapsed_seconds=perf_counter() - start, hyperparameters=hp, **result)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(identity["dataset"], epoch, stage, result,
                      round(row["elapsed_seconds"], 1), flush=True)
                if stage == "val":
                    key = (result["accuracy"], -result["loss"], -epoch)
                    if best is None or key > best:
                        best, selected = key, epoch; torch.save(model.state_dict(), checkpoint)
            if scheduler is not None: scheduler.step()
    return dict(device=str(device), workers=workers,
                train_precision="bf16 AMP" if amp else "fp32", validation_precision="fp32",
                epochs=epochs, training_seconds=perf_counter() - start,
                peak_cuda_allocated_mib=(torch.cuda.max_memory_allocated() / 2**20
                                         if device.type == "cuda" else None),
                samples={s: len(split[s]) for s in ("train", "val", "test")},
                selection="all epochs: highest validation accuracy, then lowest validation loss, then earliest epoch",
                best_epoch=selected, best_val_accuracy=best[0], deterministic_algorithms=True,
                loader_seed=SEED, benchmark_threads=1)


@torch.inference_mode()
def benchmark(model, split):
    model.eval(); transform = WEIGHTS.transforms(); elapsed = 0.0; reference = None
    for pass_index in range(4):
        labels = []
        for row in split["test"]:
            with Image.open(ROOT / row["path"]) as image:
                image.load(); start = perf_counter()
                label = split["classes"][model(transform(image.convert("RGB")).unsqueeze(0)).argmax(1).item()]
                if pass_index > 0: elapsed += perf_counter() - start
                labels.append(label)
        if reference is not None and labels != reference:
            raise RuntimeError("CPU predictions changed between passes")
        reference = labels; print(f"CPU pass {pass_index + 1}/4; timed so far {elapsed:.3f}s", flush=True)
    return reference, dict(device="cpu", batch_size=1, warmup_passes=1, timed_passes=3,
                           timed_images=3 * len(reference), elapsed_seconds=elapsed)


@torch.inference_mode()
def benchmark_gpu(model, split):
    """GPU fallback for large Imagenette ViT runs; timing is synchronized and batch 1."""
    model.eval(); model.cuda(); transform = WEIGHTS.transforms(); elapsed = 0.0; reference = None
    for pass_index in range(4):
        labels = []
        for row in split["test"]:
            with Image.open(ROOT / row["path"]) as image:
                image.load(); x = transform(image.convert("RGB")).unsqueeze(0).cuda()
                torch.cuda.synchronize(); start = perf_counter()
                label = split["classes"][model(x).argmax(1).item()]
                torch.cuda.synchronize()
                if pass_index > 0: elapsed += perf_counter() - start
                labels.append(label)
        if reference is not None and labels != reference:
            raise RuntimeError("GPU predictions changed between passes")
        reference = labels; print(f"GPU pass {pass_index + 1}/4; timed so far {elapsed:.3f}s", flush=True)
    return reference, dict(device="cuda", batch_size=1, warmup_passes=1, timed_passes=3,
                           timed_images=3 * len(reference), elapsed_seconds=elapsed)


def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"): return line.split(":", 1)[1].strip()
    return platform.processor()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def plot_history(run):
    rows = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for stage, color in (("train", "tab:blue"), ("val", "tab:orange")):
        part = [r for r in rows if r["stage"] == stage]
        axes[0].plot([r["step"] for r in part], [r["loss"] for r in part], "o-", label=stage, color=color)
        axes[1].plot([r["step"] for r in part], [r["accuracy"] for r in part], "o-", label=stage, color=color)
    axes[0].set(xlabel="epoch", ylabel="cross-entropy loss"); axes[1].set(xlabel="epoch", ylabel="accuracy")
    for ax in axes: ax.grid(alpha=0.25); ax.legend()
    fig.savefig(run / "training_curves.png", dpi=160); plt.close(fig)


def configuration(model, identity, training, workers, epochs, args):
    transform = WEIGHTS.transforms(); head = sum(p.numel() for p in model.heads.parameters())
    total = sum(p.numel() for p in model.parameters())
    path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.split("/")[-1]
    params = dict(backbone="vit_b_16", weights=str(WEIGHTS), weights_url=WEIGHTS.url,
                  weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), image_size=224,
                  preprocessing=dict(color="RGB", train_random_resized_crop=224, scale=[0.65, 1.0],
                                     ratio=[0.75, 4 / 3], horizontal_flip_probability=0.5,
                                     eval_resize_short_edge=256, eval_center_crop=224,
                                     interpolation="bilinear", antialias=True,
                                     mean=transform.mean, std=transform.std),
                  optimizer="AdamW", weight_decay=DECAY, batch_size=BATCH,
                  loss="CrossEntropyLoss", label_smoothing=SMOOTHING,
                  schedule=dict(head_only_epochs=HEAD_WARMUP_EPOCHS, full_epochs=epochs - HEAD_WARMUP_EPOCHS,
                                backbone_lr=BACKBONE_LR, head_lr=HEAD_LR, decay="cosine"),
                  inference_parameter_counts=dict(total=total, classifier=head, backbone=total - head),
                  trainable_head_only=head, trainable_full=total)
    names = ("torch", "torchvision", "numpy", "Pillow", "matplotlib")
    env = dict(platform=platform.platform(), python=platform.python_version(), cpu=cpu_name(),
               gpu=torch.cuda.get_device_name() if training["device"] == "cuda" else None,
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               packages={pkg: version(pkg) for pkg in names}, intra_op_threads=torch.get_num_threads(),
               inter_op_threads=torch.get_num_interop_threads(), cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    cmd = (f"python experiments/vit_finetune.py --dataset {identity['dataset']} --device {args.device} "
           f"--workers {workers} --epochs {epochs} --benchmark-device {args.benchmark_device}")
    return dict(**identity, smoke=False, hyperparameters=params, training=training, environment=env, command=cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SIZES, required=True); parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=4); parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--train-only", action="store_true"); parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--benchmark-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.train_only and args.benchmark_only: parser.error("Choose at most one stage")
    split, identity = load_split(args.dataset); run = ROOT / "outputs/runs" / args.dataset / "transformer" / RUN
    run.mkdir(parents=True, exist_ok=True); checkpoint = ROOT / "outputs/models" / f"{args.dataset}-{RUN}.pth"; checkpoint.parent.mkdir(parents=True, exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
    model = vit_b_16(weights=None if args.benchmark_only else WEIGHTS)
    model.heads.head = nn.Linear(model.heads.head.in_features, len(split["classes"]))
    if not args.benchmark_only:
        device = torch.device(args.device); training = fit(model.to(device), split, identity, device, args.workers, run, checkpoint, args.epochs)
        training["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        config = configuration(model, identity, training, args.workers, args.epochs, args); write_json(run / "config.json", config); plot_history(run)
        if args.train_only: return
    else:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if any(config[k] != value for k, value in identity.items()): raise ValueError("Run metadata does not match requested split")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != config["training"]["checkpoint_sha256"]: raise ValueError("Wrong checkpoint for this run")
    model.cpu().load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    labels, timing = (benchmark_gpu(model, split) if args.benchmark_device == "cuda"
                      else benchmark(model, split))
    config["environment"]["benchmark_cpu"] = cpu_name(); write_json(run / "config.json", config)
    counts = config["hyperparameters"]["inference_parameter_counts"]
    write_json(run / "pred.json", dict(**identity, split="test", classes=split["classes"], paths=[x["path"] for x in split["test"]], y_pred=labels, model_params=counts["total"], timing=timing))
    subprocess.run([sys.executable, "src/evaluate.py", "--manifest", str(MANIFEST), "--pred", str(run / "pred.json"), "--output-dir", str(run)], cwd=ROOT, check=True)
    errors = (run / "errors.jsonl").read_text(encoding="utf-8").splitlines()
    (run / "error_notes.md").write_text("# ViT-B/16 错误分析素材\n\n" + f"测试集误分 {len(errors)} 条；完整清单见 `errors.jsonl`，混淆矩阵见 `confusion.csv`。\n", encoding="utf-8")


if __name__ == "__main__": main()
