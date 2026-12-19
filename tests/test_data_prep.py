"""Check source preservation, deterministic output and image-audit failures."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('data_prep', Path(__file__).resolve().parents[1] / 'src/data_prep.py')
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class DataPreparationTest(unittest.TestCase):
    def test_reproducible_split_preserves_source(self):
        classes = ['a', 'b']
        train = [{'path': f'{label}/{i:02}.jpg', 'label': label} for label in classes for i in range(23)]
        test = [{'path': 'b/test.jpg', 'label': 'b'}, {'path': 'a/test.jpg', 'label': 'a'}]
        result = prep.write_split(classes, train, test)
        self.assertEqual(result, prep.write_split(classes, list(reversed(train)), test))
        self.assertEqual(result['test'], test)
        self.assertEqual(len(result['val']), 4)
        identities = lambda rows: {(r['path'], r['label']) for r in rows}
        self.assertEqual(identities(result['train']) | identities(result['val']), identities(train))
        self.assertFalse(identities(result['train']) & identities(result['val']))

    def test_audit_records_corruption_and_rejects_handoff(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            datasets = prep.make_smoke(root)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'datasets': datasets, 'smoke': True}))
            prep.audit_and_summarize(root, manifest, root / 'stats')
            self.assertEqual((root / 'stats/manifest.sha256').read_text().strip(), hashlib.sha256(manifest.read_bytes()).hexdigest())
            row = datasets['food101']['train'][0]
            (root / row['path']).write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError, '无法解码'):
                prep.audit_and_summarize(root, manifest, root / 'stats')
            self.assertIn('decode_error', (root / 'stats/anomalies.csv').read_text())


if __name__ == '__main__':
    unittest.main()
