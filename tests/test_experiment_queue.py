import csv
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from scripts.run_experiments import main
from test_project import temporary_test_directory
from zodiac.common import read_json


class ExperimentQueueTests(unittest.TestCase):
    def test_plan_has_twelve_consistent_stopping_configs(self):
        with temporary_test_directory() as tmp:
            with patch("sys.argv", ["run_experiments.py", "--data-root", tmp,
                                   "--output-root", tmp, "--device", "gpu:0",
                                   "--epochs", "20", "--early-stopping-patience", "4",
                                   "--early-stopping-min-delta", "0.001"]):
                main()
            configs = list((Path(tmp) / "configs").glob("*.json"))
            self.assertEqual(len(configs), 12)
            for path in configs:
                config = read_json(path)
                self.assertEqual(config["device"], "gpu:0")
                self.assertEqual(config["epochs"], 20)
                self.assertEqual(config["early_stopping_patience"], 4)
            self.assertEqual(read_json(Path(tmp) / "queue_status.json")["status"], "planned")

    def test_failed_run_stops_queue_and_preserves_other_plans(self):
        with temporary_test_directory() as tmp:
            with patch("sys.argv", ["run_experiments.py", "--data-root", tmp,
                                   "--output-root", tmp, "--run"]), \
                 patch("scripts.run_experiments.subprocess.run",
                       side_effect=subprocess.CalledProcessError(1, "trainer")) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    main()
            self.assertEqual(run.call_count, 1)
            status = read_json(Path(tmp) / "queue_status.json")
            self.assertEqual(status["status"], "failed")
            self.assertEqual(status["completed"], 0)
            with (Path(tmp) / "experiment_table.csv").open(encoding="utf-8-sig") as table:
                rows = list(csv.DictReader(table))
            self.assertEqual(len(rows), 12)
            self.assertEqual(rows[0]["status"], "failed")
            self.assertTrue(all(row["status"] == "planned" for row in rows[1:]))


if __name__ == "__main__":
    unittest.main()
