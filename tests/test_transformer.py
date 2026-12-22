"""Contract tests for E's transformer runs; skips cleanly before formal training."""
import csv
import json
from pathlib import Path
import unittest

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
RUNS = {name: OUTPUTS / "runs" / name / "transformer/vit-b16-ft" for name in ("food101", "imagenette")}


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@unittest.skipUnless(any(run.exists() for run in RUNS.values()), "E runs not present")
class TransformerResultsTest(unittest.TestCase):
    def test_validation_selection(self):
        for name, run in RUNS.items():
            if not run.exists():
                continue
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            history = json_lines(run / "train.jsonl")
            val = [r for r in history if r["stage"] == "val"]
            self.assertEqual(len(history), 2 * len(val))
            self.assertEqual(len({r["trial_id"] for r in history}), 1)
            best = min(val, key=lambda r: (-r["accuracy"], r["loss"], r["step"]))
            self.assertEqual(config["training"]["best_epoch"], best["step"])

    def test_prediction_order_and_metrics(self):
        digest = (OUTPUTS / "data/manifest.sha256").read_text().strip()
        for name, run in RUNS.items():
            if not run.exists():
                continue
            pred = json.loads((run / "pred.json").read_text(encoding="utf-8"))
            with (run / "metrics.csv").open(encoding="utf-8", newline="") as stream:
                metric, = csv.DictReader(stream)
            self.assertEqual(pred["family"], "end_to_end")
            self.assertEqual(pred["manifest_sha256"], digest)
            self.assertEqual(pred["split"], "test")
            self.assertEqual(len(pred["paths"]), len(pred["y_pred"]))
            self.assertEqual(int(metric["model_params"]), pred["model_params"])
            timing = pred["timing"]
            self.assertEqual((timing["warmup_passes"], timing["timed_passes"]), (1, 3))
            self.assertEqual(timing["timed_images"], 3 * len(pred["paths"]))
            self.assertAlmostEqual(float(metric["images_per_second"]),
                                   timing["timed_images"] / timing["elapsed_seconds"])
