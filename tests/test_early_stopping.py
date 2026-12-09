import unittest
from pathlib import Path
from unittest.mock import patch

from test_project import create_dataset, temporary_test_directory
from zodiac.common import load_classes, read_json
from zodiac.engine import DEFAULTS, train, validate_config
from zodiac.metrics import classification_metrics


class EarlyStoppingTests(unittest.TestCase):
    def test_invalid_stopping_config(self):
        for changes in ({"early_stopping_patience":-1}, {"early_stopping_patience":1.5},
                        {"early_stopping_min_delta":-0.1}, {"early_stopping_min_delta":float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_config({**DEFAULTS, **changes})

    def test_stops_without_losing_a_small_checkpoint_improvement(self):
        with temporary_test_directory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            create_dataset(root)
            classes = load_classes(root)
            results = []
            for score in (0.8, 0.8005, 0.8):
                metrics = classification_metrics(list(range(12)), list(range(12)), classes)
                metrics.update(accuracy=score, macro_f1=score, loss=1.0)
                results.append((metrics, [], [], []))
            output = Path(tmp) / "run"
            # Run real train/save code on synthetic data with controlled validation
            # scores. Small improvement must save a checkpoint without resetting
            # patience; the test split must never be evaluated.
            with patch("zodiac.engine.evaluate_model", side_effect=results) as evaluate:
                meta = train({"pretrained":False, "epochs":8, "batch_size":4,
                              "image_size":32, "device":"cpu",
                              "early_stopping_patience":2, "early_stopping_min_delta":0.001},
                             root, output, limit_per_class=1)
            self.assertEqual(evaluate.call_count, 3)
            self.assertEqual(meta["best_epoch"], 2)
            self.assertEqual(meta["best_valid_accuracy"], 0.8005)
            self.assertEqual(meta["completed_epochs"], 3)
            self.assertTrue(meta["stopped_early"])
            self.assertEqual(meta["stop_reason"], "early_stopping")
            self.assertTrue((output / "best.pdparams").is_file())
            self.assertFalse((output / "evaluation_test").exists())
            self.assertEqual(read_json(output / "metadata.json"), meta)


if __name__ == "__main__":
    unittest.main()
