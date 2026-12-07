import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from test_project import temporary_test_directory
from zodiac.tracking import create_tracker, SwanLabTracker


class SwanLabTrackingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=temporary_test_directory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def fake_sdk(self):
        sdk=MagicMock()
        sdk.Settings.return_value.api_key="local-test-placeholder"
        run=sdk.init.return_value
        run.id="test123"
        run.url="https://swanlab.cn/test/project/runs/test123"
        run.dir=self.root/"sdk"
        return sdk,run

    def test_factory_selects_swanlab(self):
        self.assertIsInstance(create_tracker({"provider":"swanlab"},{},self.root),SwanLabTracker)

    def test_epoch_steps_and_summary(self):
        sdk,run=self.fake_sdk()
        with patch.dict("sys.modules",{"swanlab":sdk}):
            with create_tracker({"provider":"swanlab","mode":"offline"},
                                {"model":"resnet18","api_key":"private"},self.root) as tracker:
                tracker.log({"epoch":2,"epoch/valid_accuracy":0.7})
                tracker.log({"batch/global_step":20,"batch/train_loss":0.5})
                tracker.summary({"best_epoch":2})
        self.assertEqual(run.log.call_args_list[0].kwargs["step"],2)
        self.assertEqual(run.log.call_args_list[1].kwargs["step"],20)
        self.assertEqual(sdk.init.call_args.kwargs["config"],{"model":"resnet18"})
        self.assertFalse(sdk.init.call_args.kwargs["public"])
        run.config.update.assert_called_with({"result_summary":{"best_epoch":2}})
        self.assertEqual(run.finish.call_args.kwargs["state"],"success")
        self.assertEqual(json.loads((self.root/"tracking.json").read_text())["provider"],"swanlab")

    def test_missing_login_does_not_create_cloud_run(self):
        sdk,run=self.fake_sdk()
        sdk.Settings.return_value.api_key=None
        with patch.dict("sys.modules",{"swanlab":sdk}):
            with self.assertRaisesRegex(RuntimeError,"not logged in"):
                with create_tracker({"provider":"swanlab","mode":"online"},{},self.root):
                    pass
        sdk.init.assert_not_called()

    def test_failed_swanlab_log_keeps_local_training(self):
        sdk,run=self.fake_sdk()
        run.log.side_effect=OSError("offline")
        with patch.dict("sys.modules",{"swanlab":sdk}):
            with create_tracker({"provider":"swanlab","mode":"offline"},{},self.root) as tracker:
                with self.assertWarns(UserWarning):
                    tracker.log({"epoch":1})
        self.assertEqual(json.loads((self.root/"tracking.json").read_text())["state"],"sync_error")

    def test_training_error_propagates(self):
        sdk,run=self.fake_sdk()
        with patch.dict("sys.modules",{"swanlab":sdk}):
            with self.assertRaisesRegex(RuntimeError,"training error"):
                with create_tracker({"provider":"swanlab","mode":"offline"},{},self.root):
                    raise RuntimeError("training error")
        self.assertEqual(run.finish.call_args.kwargs["state"],"crashed")
