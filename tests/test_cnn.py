"""Verify D's published runs without requiring images, checkpoints or PyTorch."""
from collections import Counter
import csv
import json
from pathlib import Path
import unittest


OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
RUNS = {name: OUTPUTS / "runs" / name / "end_to_end/resnet18-ft"
        for name in ("food101", "imagenette")}


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@unittest.skipUnless(any(run.exists() for run in RUNS.values()), "D runs not present")
class CnnResultsTest(unittest.TestCase):
    def test_validation_selection(self):
        for name, run in RUNS.items():
            with self.subTest(dataset=name):
                config = json.loads((run / "config.json").read_text(encoding="utf-8"))
                history = json_lines(run / "train.jsonl")
                self.assertEqual(len({r["trial_id"] for r in history}), 1)
                val = [r for r in history if r["stage"] == "val"]
                self.assertCountEqual(
                    [(r["step"], r["stage"]) for r in history],
                    [(step, stage) for step in range(1, len(val) + 1) for stage in ("train", "val")],
                )
                candidates = [r for r in val if r["step"] >= 2]
                self.assertTrue(candidates)
                self.assertTrue(all(r["hyperparameters"]["phase"] == "full" for r in candidates))
                best = min(candidates, key=lambda r: (-r["accuracy"], r["loss"], r["step"]))
                self.assertEqual(config["training"]["best_epoch"], best["step"])

    def test_prediction_and_evaluation(self):
        digest = (OUTPUTS / "data/manifest.sha256").read_text().strip()
        for name, run in RUNS.items():
            with self.subTest(dataset=name):
                reference = OUTPUTS / "runs" / name / "deep_features/resnet18-linear"
                frozen = json.loads((reference / "pred.json").read_text(encoding="utf-8"))
                pred = json.loads((run / "pred.json").read_text(encoding="utf-8"))
                config = json.loads((run / "config.json").read_text(encoding="utf-8"))
                with (run / "metrics.csv").open(encoding="utf-8", newline="") as stream:
                    metrics, = csv.DictReader(stream)
                for record in (config, pred, metrics):
                    self.assertEqual(record["dataset"], name)
                    self.assertEqual(record["family"], "end_to_end")
                    self.assertEqual(record["run_id"], run.name)
                    self.assertEqual(record["manifest_sha256"], digest)
                    self.assertEqual(int(record["seed"]), 42)
                for field in ("classes", "paths", "split", "manifest_sha256"):
                    self.assertEqual(pred[field], frozen[field])
                self.assertLessEqual(set(pred["y_pred"]), set(pred["classes"]))
                timing = pred["timing"]
                self.assertEqual((timing["device"], timing["batch_size"]), ("cpu", 1))
                self.assertEqual((timing["warmup_passes"], timing["timed_passes"]), (1, 3))
                self.assertEqual(timing["timed_images"], 3 * len(pred["paths"]))
                self.assertEqual(int(metrics["model_params"]), pred["model_params"])
                self.assertAlmostEqual(float(metrics["images_per_second"]),
                                       timing["timed_images"] / timing["elapsed_seconds"])

                # Recover test labels from C's predictions and its complete error list.
                truth = dict(zip(frozen["paths"], frozen["y_pred"], strict=True))
                for error in json_lines(reference / "errors.jsonl"):
                    truth[error["path"]] = error["true_label"]
                counts = Counter()
                errors = []
                for path, label in zip(pred["paths"], pred["y_pred"], strict=True):
                    true = truth[path]
                    counts[true, label] += 1
                    if true != label:
                        errors.append({"path": path, "true_label": true, "pred_label": label})
                self.assertEqual(json_lines(run / "errors.jsonl"), errors)
                classes = pred["classes"]
                with (run / "confusion.csv").open(encoding="utf-8", newline="") as stream:
                    rows = csv.reader(stream)
                    self.assertEqual(next(rows), ["true_label", *classes])
                    expected = [[x] + [str(counts[x, y]) for y in classes] for x in classes]
                    self.assertEqual(list(rows), expected)
                scores = [2 * counts[x, x] / sum(counts[x, y] + counts[y, x] for y in classes)
                          for x in classes]
                self.assertEqual(int(metrics["n_test"]), len(truth))
                self.assertAlmostEqual(float(metrics["accuracy"]), 1 - len(errors) / len(truth))
                self.assertAlmostEqual(float(metrics["macro_f1"]), sum(scores) / len(classes))
