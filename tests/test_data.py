from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from cnsr_net_post.data import dataset_records


class DatasetIndexTests(unittest.TestCase):
    def test_mvtec_index_reads_train_good_test_and_masks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "mvtec"
            (root / "bottle" / "train" / "good").mkdir(parents=True)
            (root / "bottle" / "test" / "good").mkdir(parents=True)
            (root / "bottle" / "test" / "broken").mkdir(parents=True)
            (root / "bottle" / "ground_truth" / "broken").mkdir(parents=True)
            (root / "bottle" / "train" / "good" / "train.png").touch()
            (root / "bottle" / "test" / "good" / "good.png").touch()
            (root / "bottle" / "test" / "broken" / "bad.png").touch()
            mask = root / "bottle" / "ground_truth" / "broken" / "bad_mask.png"
            mask.touch()

            rows = dataset_records(temporary, "mvtec")

        self.assertEqual([(row.split, row.label) for row in rows], [("train", 0), ("test", 0), ("test", 1)])
        self.assertTrue(rows[-1].mask_path.endswith("bad_mask.png"))
        self.assertEqual(rows[0].class_name, "bottle")

    def test_visa_index_uses_official_one_class_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "visa"
            split_dir = root / "split_csv"
            split_dir.mkdir(parents=True)
            (root / "candle" / "Data" / "Images" / "Normal").mkdir(parents=True)
            (root / "candle" / "Data" / "Images" / "Anomaly").mkdir(parents=True)
            (root / "candle" / "Data" / "Masks" / "Anomaly").mkdir(parents=True)
            (root / "candle" / "Data" / "Images" / "Normal" / "ok.JPG").touch()
            (root / "candle" / "Data" / "Images" / "Anomaly" / "bad.JPG").touch()
            (root / "candle" / "Data" / "Masks" / "Anomaly" / "bad.png").touch()
            with (split_dir / "1cls.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["object", "split", "label", "image", "mask"])
                writer.writeheader()
                writer.writerow({"object": "candle", "split": "train", "label": "normal", "image": "candle/Data/Images/Normal/ok.JPG", "mask": ""})
                writer.writerow({"object": "candle", "split": "test", "label": "anomaly", "image": "candle/Data/Images/Anomaly/bad.JPG", "mask": "candle/Data/Masks/Anomaly/bad.png"})

            rows = dataset_records(temporary, "visa")

        self.assertEqual([(row.split, row.label) for row in rows], [("train", 0), ("test", 1)])
        self.assertTrue(rows[-1].mask_path.endswith("bad.png"))

    def test_realiad_json_uses_ok_as_normal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "realiad"
            (root / "audiojack" / "OK").mkdir(parents=True)
            (root / "audiojack" / "NG" / "BX").mkdir(parents=True)
            (root / "audiojack" / "OK" / "ok.jpg").touch()
            (root / "audiojack" / "NG" / "BX" / "bad.jpg").touch()
            annotations = root / "realiad_jsons"
            annotations.mkdir()
            payload = {
                "meta": {"normal_class": "OK"},
                "train": [{"anomaly_class": "OK", "image_path": "OK/ok.jpg", "mask_path": None}],
                "test": [{"anomaly_class": "BX", "image_path": "NG/BX/bad.jpg", "mask_path": None}],
            }
            (annotations / "audiojack.json").write_text(json.dumps(payload))

            rows = dataset_records(temporary, "realiad")

        self.assertEqual([(row.split, row.label) for row in rows], [("train", 0), ("test", 1)])


if __name__ == "__main__":
    unittest.main()
