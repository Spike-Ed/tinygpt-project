import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import torch

from finetune import binary_metrics, load_sms, split_sms


class TestSms(unittest.TestCase):
    def test_duplicate_and_conflicting_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sms.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr(
                    "SMSSpamCollection",
                    "ham\tHello friend\nham\t hello   FRIEND \n"
                    "ham\tconflict\nspam\tCONFLICT\nspam\tFree prize\n",
                )
            rows, counts = load_sms(path)
            self.assertEqual(rows, [("Hello friend", 0), ("Free prize", 1)])
            self.assertEqual(counts, {"raw_rows": 5, "duplicates_removed": 1, "conflicting_rows_removed": 2})

    def test_stratified_split_covers_each_record_once(self):
        rows = [(f"sample {index}", index // 10) for index in range(20)]
        splits = split_sms(rows, seed=123)
        self.assertEqual({key: len(values) for key, values in splits.items()}, {"train": 16, "val": 2, "test": 2})
        self.assertCountEqual([row for values in splits.values() for row in values], rows)
        self.assertTrue(all({label for _, label in values} == {0, 1} for values in splits.values()))

    def test_precision_recall_and_f1_treat_spam_as_positive(self):
        result = binary_metrics(torch.tensor([1, 1, 1, 0, 0]), torch.tensor([1, 1, 0, 1, 0]))
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["tn"]), (2, 1, 1, 1))
        self.assertAlmostEqual(result["accuracy"], 0.6)
        for metric in ("precision", "recall", "f1"):
            self.assertAlmostEqual(result[metric], 2 / 3)


if __name__ == "__main__":
    unittest.main()
