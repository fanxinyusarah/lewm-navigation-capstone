import csv
import tempfile
import unittest
from pathlib import Path

from nav_lewm.export_matched_curves import METRICS, parse_csv


class ExportMatchedCurvesTest(unittest.TestCase):
    def fixture(self, path, missing=False, nonfinite=False):
        fields = ['epoch', 'step'] + [f'fit/{m}' for m in METRICS] + [f'validate/{m}_epoch' for m in METRICS]
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerow({'epoch': 0, 'step': 0, **{f'validate/{m}_epoch': 99 for m in METRICS}})
            for epoch in range(10):
                for step in range(epoch * 50, (epoch + 1) * 50):
                    if missing and step == 499:
                        continue
                    value = float('nan') if nonfinite and step == 499 else .1
                    writer.writerow({'epoch': epoch, 'step': step, **{f'fit/{m}': value for m in METRICS}})
                writer.writerow({'epoch': epoch, 'step': epoch * 50 + 49,
                                 **{f'validate/{m}_epoch': epoch + .25 for m in METRICS}})

    def test_exact_budget_and_real_validation_overrides_sanity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'metrics.csv'
            self.fixture(path)
            result = parse_csv(path)
            self.assertEqual(len(result['updates']), 500)
            self.assertEqual(result['seen_val_epoch']['pred_loss'], [e + .25 for e in range(10)])
            self.assertEqual(result['train_epoch_means']['pred_loss'], [.1] * 10)

    def test_rejects_missing_or_nonfinite_updates(self):
        for mode in ('missing', 'nonfinite'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'metrics.csv'
                self.fixture(path, **{mode: True})
                with self.assertRaises(ValueError):
                    parse_csv(path)


if __name__ == '__main__':
    unittest.main()
