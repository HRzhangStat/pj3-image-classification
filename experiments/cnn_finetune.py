"""Package D: fine-tune ResNet-18 on A's official splits, then time CPU prediction."""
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
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifest.json"
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
SEED = 42
RUN = "resnet18-ft"
SIZES = {"food101": (4050, 450, 1500), "imagenette": (8525, 944, 3925)}
EPOCHS = 8
BATCH = 64
HEAD_WARMUP_LR = 0.003
BACKBONE_LR = 0.00005
HEAD_LR = 0.0005
DECAY = 0.01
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
    return split, dict(schema_version=1, dataset=name, seed=SEED, family="end_to_end",
                       run_id=RUN, manifest_sha256=digest)


class Images(Dataset):
    def __init__(self, split, stage):
        self.rows = split[stage]
        self.indices = {label: i for i, label in enumerate(split["classes"])}
        self.transform = WEIGHTS.transforms()
        if stage == "train":
            self.transform = T.Compose([
                T.RandomResizedCrop(224, scale=(0.65, 1.0), antialias=True),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(self.transform.mean, self.transform.std),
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


def run_epoch(model, loader, criterion, device, optimizer, bf16):
    """Aggregate online scores by sample. A frozen backbone also freezes BN statistics."""
    training = optimizer is not None
    model.train(training and model.conv1.weight.requires_grad)
    model.fc.train(training)
    n = model.fc.out_features
    losses, predictions, targets = [], [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and training):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            losses.append(loss.detach() * len(y))
            predictions.append(logits.detach().argmax(1))
            targets.append(y)
    codes = (torch.cat(targets) * n + torch.cat(predictions)).cpu()
    cm = torch.bincount(codes, minlength=n*n).reshape(n, n)
    f1 = 2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return dict(loss=torch.stack(losses).sum().item() / len(codes),
                accuracy=cm.diag().sum().item() / len(codes), macro_f1=f1.mean().item())


def fit(model, split, identity, device, workers, run, checkpoint):
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    train = DataLoader(Images(split, "train"), batch_size=BATCH, shuffle=True,
                       generator=torch.Generator().manual_seed(SEED), worker_init_fn=seed_worker,
                       num_workers=workers, persistent_workers=workers > 0,
                       pin_memory=device.type == "cuda")
    val = DataLoader(Images(split, "val"), batch_size=BATCH, shuffle=False)
    criterion = nn.CrossEntropyLoss(label_smoothing=SMOOTHING)
    body = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=HEAD_WARMUP_LR, weight_decay=DECAY)
    best = None
    with (run / "train.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, EPOCHS + 1):
            if epoch == 2:
                model.requires_grad_(True)
                optimizer = torch.optim.AdamW([
                    {"params": body, "lr": BACKBONE_LR},
                    {"params": model.fc.parameters(), "lr": HEAD_LR},
                ], weight_decay=DECAY)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS - 1)
            hp = dict(phase="head" if epoch == 1 else "full", batch_size=BATCH,
                      backbone_lr=0.0 if epoch == 1 else optimizer.param_groups[0]["lr"],
                      head_lr=optimizer.param_groups[-1]["lr"], weight_decay=DECAY,
                      label_smoothing=SMOOTHING)
            for stage, loader in (("train", train), ("val", val)):
                scores = run_epoch(model, loader, criterion, device,
                                   optimizer if stage == "train" else None, bf16)
                row = dict(**identity, trial_id="two-stage", stage=stage, step=epoch,
                           elapsed_seconds=perf_counter() - start, hyperparameters=hp, **scores)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(identity["dataset"], epoch, stage, scores, round(row["elapsed_seconds"], 1),
                      flush=True)
                # The first epoch is a head-only warm-up, ineligible for the fine-tuned run.
                if stage == "val" and epoch >= 2:
                    key = (scores["accuracy"], -scores["loss"])
                    if best is None or key > best:
                        best, selected = key, epoch
                        torch.save(model.state_dict(), checkpoint)
            if epoch > 1:
                scheduler.step()
    return dict(device=str(device), workers=workers, train_precision="bf16 AMP" if bf16 else "fp32",
                validation_precision="fp32", epochs=EPOCHS, training_seconds=perf_counter() - start,
                peak_cuda_allocated_mib=(torch.cuda.max_memory_allocated() / 2**20
                                         if device.type == "cuda" else None),
                samples={s: len(split[s]) for s in ("train", "val", "test")},
                selection="full-network epochs 2-8: highest val accuracy, then lowest val loss, then earliest epoch",
                best_epoch=selected, best_val_accuracy=best[0], deterministic_algorithms=True,
                loader_seed=SEED, benchmark_threads=1)


@torch.inference_mode()
def benchmark(model, split):
    """Exclude disk I/O and decoding, but include RGB conversion through argmax."""
    model.eval()
    transform = WEIGHTS.transforms()
    elapsed = 0.0
    reference = None
    for index in range(4):
        labels = []
        for row in split["test"]:
            with Image.open(ROOT / row["path"]) as image:
                image.load()
                start = perf_counter()
                x = transform(image.convert("RGB")).unsqueeze(0)
                logits = model(x.contiguous(memory_format=torch.channels_last))
                label = split["classes"][logits.argmax(1).item()]
                if index > 0:
                    elapsed += perf_counter() - start
                labels.append(label)
        if reference is not None and labels != reference:
            raise RuntimeError("CPU predictions changed between passes")
        reference = labels
        print(f"CPU pass {index+1}/4; timed so far {elapsed:.3f}s", flush=True)
    return reference, dict(device="cpu", batch_size=1, warmup_passes=1, timed_passes=3,
                           timed_images=3 * len(reference), elapsed_seconds=elapsed)


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def configuration(model, identity, training, workers):
    transform = WEIGHTS.transforms()
    head = sum(p.numel() for p in model.fc.parameters())
    trainable = sum(p.numel() for p in model.parameters())
    bn = sum(b.numel() for name, b in model.named_buffers()
             if name.endswith(("running_mean", "running_var")))
    counts = dict(backbone=trainable - head, bn_running_statistics=bn, classifier=head)
    path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.url.split("/")[-1]
    params = dict(
        backbone="resnet18", weights=str(WEIGHTS), weights_url=WEIGHTS.url,
        weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        preprocessing=dict(color="RGB", train_random_resized_crop=224, scale=[0.65, 1.0],
                           ratio=[0.75, 4/3], horizontal_flip_probability=0.5,
                           eval_resize_short_edge=256, eval_center_crop=224,
                           interpolation="bilinear", antialias=True,
                           mean=transform.mean, std=transform.std),
        optimizer="AdamW", weight_decay=DECAY, batch_size=BATCH,
        loss="CrossEntropyLoss", label_smoothing=SMOOTHING,
        schedule=dict(head_only_epochs=1, frozen_batchnorm_epoch_1=True, warmup_lr=HEAD_WARMUP_LR,
                      full_epochs=EPOCHS-1, backbone_lr=BACKBONE_LR, head_lr=HEAD_LR,
                      decay="new AdamW at epoch 2; cosine after each full epoch to zero"),
        inference_parameter_counts=counts, trainable_head_only=head, trainable_full=trainable,
    )
    env = dict(platform=platform.platform(), python=platform.python_version(), cpu=cpu_name(),
               gpu=torch.cuda.get_device_name() if training["device"] == "cuda" else None,
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
               packages={pkg: version(pkg) for pkg in
                         ("torch", "torchvision", "numpy", "Pillow", "matplotlib")},
               intra_op_threads=torch.get_num_threads(), inter_op_threads=torch.get_num_interop_threads(),
               cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"])
    cmd = (f"python experiments/cnn_finetune.py --dataset {identity['dataset']} "
           f"--device {training['device']} --workers {workers}")
    return dict(**identity, smoke=False, hyperparameters=params, training=training,
                environment=env, command=cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SIZES, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--train-only", action="store_true", help="Save a local model for later timing")
    parser.add_argument("--benchmark-only", action="store_true", help="Evaluate a saved local model")
    args = parser.parse_args()
    if args.train_only and args.benchmark_only:
        parser.error("Choose at most one stage")
    split, identity = load_split(args.dataset)
    run = ROOT / "outputs/runs" / args.dataset / "end_to_end" / RUN
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / "outputs/models" / f"{args.dataset}-{RUN}.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model = resnet18(weights=None if args.benchmark_only else WEIGHTS)
    model.fc = nn.Linear(model.fc.in_features, len(split["classes"]))
    model.to(memory_format=torch.channels_last)
    if not args.benchmark_only:
        device = torch.device(args.device)
        training = fit(model.to(device), split, identity, device, args.workers, run, checkpoint)
        training["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        config = configuration(model, identity, training, args.workers)
        write_json(run / "config.json", config)
        subprocess.run([sys.executable, "experiments/plot_cnn.py", run], cwd=ROOT, check=True)
        if args.train_only:
            return
    else:
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if any(config[k] != value for k, value in identity.items()):
            raise ValueError("Run metadata does not match the requested split")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != config["training"]["checkpoint_sha256"]:
            raise ValueError("Wrong checkpoint for this run")
    model.cpu().load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    labels, timing = benchmark(model, split)
    config["environment"]["benchmark_cpu"] = cpu_name()
    write_json(run / "config.json", config)
    counts = config["hyperparameters"]["inference_parameter_counts"]
    write_json(run / "pred.json", dict(**identity, split="test", classes=split["classes"],
                                       paths=[x["path"] for x in split["test"]], y_pred=labels,
                                       model_params=sum(counts.values()), timing=timing))
    subprocess.run([sys.executable, "src/evaluate.py", "--manifest", MANIFEST,
                    "--pred", run / "pred.json", "--output-dir", run], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
