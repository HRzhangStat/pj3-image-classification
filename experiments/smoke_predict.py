"""Write synthetic predictions, training log and config for one smoke run."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", required=True, choices=["food101", "imagenette"])
    parser.add_argument("--family", required=True,
                        choices=["global", "local", "deep_features", "end_to_end"])
    args = parser.parse_args()
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    if not manifest["smoke"]:
        parser.error("仅接受合成数据清单")
    dataset = manifest["datasets"][args.dataset]
    paths = [record["path"] for record in dataset["test"]]
    predictions = [
        "dark" if (args.root / path).read_bytes()[-1] < 128 else "light"
        for path in paths
    ]
    predictions[0] = "light"
    identity = {
        "schema_version": 1, "dataset": args.dataset, "family": args.family,
        "run_id": "smoke", "seed": manifest["seed"],
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
    }
    configuration = {
        **identity, "smoke": True, "hyperparameters": {},
        "training": {"strategy": "synthetic_fixture"},
        "environment": {"python": "standard library", "device": "cpu-fixture"},
        "command": "bash scripts/smoke.sh",
    }
    prediction = {
        **identity, "split": "test", "classes": dataset["classes"],
        "paths": paths, "y_pred": predictions, "model_params": 1,
        "timing": {
            "device": "cpu-fixture", "batch_size": 1, "warmup_passes": 1,
            "timed_passes": 3, "timed_images": 3 * len(paths), "elapsed_seconds": 3.0,
        },
    }
    log = {
        "schema_version": 1, "dataset": args.dataset, "family": args.family,
        "run_id": "smoke", "seed": manifest["seed"], "trial_id": "fixture", "stage": "val",
        "step": 1, "elapsed_seconds": 0, "loss": None, "accuracy": 1.0, "macro_f1": 1.0,
        "hyperparameters": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (("pred.json", prediction), ("config.json", configuration)):
        (args.output_dir / name).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    (args.output_dir / "train.jsonl").write_text(json.dumps(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
