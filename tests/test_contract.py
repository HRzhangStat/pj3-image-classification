"""Exercise the file contract through the same commands used by the group."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class FileContractTest(unittest.TestCase):
    def test_smoke_and_manifest_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["bash", "scripts/smoke.sh", temp], cwd=ROOT, check=True,
                           capture_output=True, text=True)
            manifest_path = root / "data/manifest.json"
            manifest = manifest_path.read_bytes()
            data = json.loads(manifest)
            self.assertEqual(data["seed"], 42)
            self.assertEqual(set(data["datasets"]), {"food101", "imagenette"})
            for dataset in data["datasets"].values():
                sets = []
                for split in ("train", "val", "test"):
                    rows = dataset[split]
                    self.assertEqual({row["label"] for row in rows}, set(dataset["classes"]))
                    self.assertTrue(all((root / row["path"]).is_file() for row in rows))
                    sets.append({row["path"] for row in rows})
                self.assertEqual([len(paths) for paths in sets], [18, 2, 4])
                self.assertEqual(len(set.union(*sets)), 24)

            runs = sorted((root / "outputs/runs").glob("*/*/smoke"))
            self.assertEqual(
                {(run.parent.parent.name, run.parent.name) for run in runs},
                {(dataset, family) for dataset in ("food101", "imagenette")
                 for family in ("global", "local", "deep_features", "end_to_end")},
            )
            for run in runs:
                with (run / "metrics.csv").open(newline="") as stream:
                    metrics, = csv.DictReader(stream)
                self.assertEqual(metrics["manifest_sha256"], hashlib.sha256(manifest).hexdigest())
                self.assertEqual(float(metrics["accuracy"]), 0.75)
                self.assertAlmostEqual(float(metrics["macro_f1"]), 11 / 15)
                self.assertEqual(float(metrics["images_per_second"]), 4)
                self.assertEqual(int(metrics["model_params"]), 1)
                self.assertEqual((run / "confusion.csv").read_text().splitlines(),
                                 ["true_label,dark,light", "dark,1,1", "light,0,2"])
                error, = map(json.loads, (run / "errors.jsonl").read_text().splitlines())
                self.assertEqual((error["true_label"], error["pred_label"]), ("dark", "light"))
                pred = json.loads((run / "pred.json").read_text())
                self.assertIn(error["path"], pred["paths"])
                log, = map(json.loads, (run / "train.jsonl").read_text().splitlines())
                config = json.loads((run / "config.json").read_text())
                for key in ("dataset", "family", "run_id", "seed"):
                    self.assertEqual(log[key], config[key])
                    self.assertEqual(config[key], pred[key])

            pred["paths"].reverse()
            invalid = root / "invalid.json"
            invalid.write_text(json.dumps(pred))
            result = subprocess.run([
                "python3", "src/evaluate.py", "--manifest", str(manifest_path),
                "--pred", str(invalid), "--output-dir", str(root / "invalid"),
            ], cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("顺序一致", result.stderr)
            self.assertFalse((root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
