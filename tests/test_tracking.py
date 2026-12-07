import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from test_project import temporary_test_directory
from zodiac.tracking import ExperimentTracker
from scripts.share_existing_run import completed_epochs


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=temporary_test_directory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def fake_sdk(self):
        run=MagicMock()
        run.id="test123"
        run.url="https://wandb.ai/test/project/runs/test123"
        run.dir=str(self.root/"sdk")
        sdk=MagicMock()
        sdk.api.api_key="local-test-placeholder"
        sdk.init.return_value=run
        return sdk,run

    def test_disabled_tracker_does_not_create_files(self):
        with ExperimentTracker(None,{},self.root/"run") as tracker:
            tracker.log({"epoch":1})
        self.assertFalse((self.root/"run").exists())

    def test_only_allowed_config_and_scalars_shared(self):
        sdk,run=self.fake_sdk()
        config={"model":"resnet18","learning_rate":0.001,"api_key":"SECRET","data_root":"private"}
        with patch.dict("sys.modules",{"wandb":sdk}):
            with ExperimentTracker({"mode":"offline"},config,self.root/"run") as tracker:
                tracker.log({"epoch":1,"epoch/valid_accuracy":0.5})
                tracker.summary({"best_epoch":1})
        self.assertEqual(sdk.init.call_args.kwargs["config"],{"model":"resnet18","learning_rate":0.001})
        self.assertEqual(run.finish.call_args.kwargs["exit_code"],0)
        run.log.assert_called_once()
        self.assertEqual(json.loads((self.root/"run/tracking.json").read_text())["state"],"finished")

    def test_failed_log_preserves_local_training(self):
        sdk,run=self.fake_sdk()
        run.log.side_effect=OSError("network down")
        with patch.dict("sys.modules",{"wandb":sdk}):
            with ExperimentTracker({"mode":"offline"},{},self.root/"run") as tracker:
                with self.assertWarns(UserWarning):
                    tracker.log({"epoch":1})
                tracker.log({"epoch":2})
        self.assertEqual(run.log.call_count,1)
        self.assertEqual(json.loads((self.root/"run/tracking.json").read_text())["state"],"sync_error")

    def test_training_error_is_not_swallowed(self):
        sdk,run=self.fake_sdk()
        with patch.dict("sys.modules",{"wandb":sdk}):
            with self.assertRaisesRegex(RuntimeError,"training error"):
                with ExperimentTracker({"mode":"offline"},{},self.root/"run"):
                    raise RuntimeError("training error")
        self.assertEqual(run.finish.call_args.kwargs["exit_code"],1)

    def test_unlogged_online_mode_stops_before_cloud_init(self):
        sdk,run=self.fake_sdk()
        sdk.api.api_key=None
        with patch.dict("sys.modules",{"wandb":sdk}):
            with self.assertRaisesRegex(RuntimeError,"not logged in"):
                with ExperimentTracker({"mode":"online"},{},self.root/"run"):
                    pass
        sdk.init.assert_not_called()

    def test_existing_history_ignores_partial_last_line(self):
        path=self.root/"history.csv"
        header="epoch,train_loss,train_accuracy,valid_loss,valid_accuracy,valid_macro_f1,elapsed_seconds\n"
        path.write_text(header+"1,2,0.1,2,0.2,0.1,4\n2,1",encoding="utf-8")
        records=completed_epochs(self.root)
        self.assertEqual(len(records),1)
        self.assertEqual(records[0]["epoch"],1)
