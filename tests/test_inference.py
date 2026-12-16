from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import importlib.util
import shutil
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from zodiac.common import PROJECT_ROOT, load_classes, write_json
from zodiac.data import MEAN, STD
from test_project import temporary_test_directory


@unittest.skipUnless(importlib.util.find_spec("paddle"), "PaddlePaddle is not installed")
class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import paddle
        from zodiac.models import build_model

        cls.temp = temporary_test_directory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.checkpoint = cls.root / "runs" / "fixture"
        cls.checkpoint.mkdir(parents=True)
        with paddle.base.dygraph.guard("cpu"):
            paddle.seed(42)
            model = build_model("resnet18")
            paddle.save(model.state_dict(), str(cls.checkpoint / "best.pdparams"))
        write_json(cls.checkpoint / "metadata.json", {
            "schema_version": 1, "model": "resnet18", "smoke_only": True,
            "classes": load_classes(PROJECT_ROOT),
            "preprocess": {"image_size": 32, "mean": MEAN, "std": STD},
        })
        cls.image = cls.root / "sample.png"
        Image.new("RGB", (40, 32), (80, 120, 160)).save(cls.image)

    def test_load_and_predict_in_static_mode_restore_caller(self):
        import paddle
        from zodiac.inference import Predictor

        paddle.enable_static()
        try:
            predictor = Predictor(self.checkpoint)
            self.assertFalse(paddle.in_dynamic_mode())
            result = predictor.predict(self.image, top_k=12)
            self.assertFalse(paddle.in_dynamic_mode())
            self.assertEqual({row["id"] for row in result}, set(range(12)))
            self.assertTrue(all(np.isfinite(row["score"]) for row in result))
            self.assertAlmostEqual(sum(row["score"] for row in result), 1, places=5)
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                with patch.object(predictor.model, "forward", side_effect=RuntimeError("fixture failure")):
                    predictor.predict(self.image)
            self.assertFalse(paddle.in_dynamic_mode())
        finally:
            paddle.disable_static()

    def test_cached_predictor_across_threads(self):
        import paddle
        from zodiac.inference import Predictor

        predictor = Predictor(self.checkpoint)
        expected = predictor.predict(self.image)

        def predict_in_worker(static):
            if static:
                paddle.enable_static()
            try:
                mode = paddle.in_dynamic_mode()
                result = predictor.predict(self.image)
                self.assertEqual(paddle.in_dynamic_mode(), mode)
                return result
            finally:
                paddle.disable_static()

        # Fresh workers model Streamlit reruns, including ambient static mode.
        for static in (False, True):
            with ThreadPoolExecutor(max_workers=1) as pool:
                self.assertEqual(pool.submit(predict_in_worker, static).result(), expected)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: predictor.predict(self.image), range(4)))
        self.assertTrue(all(result == expected for result in results))

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is not installed")
    def test_page_recognizes_upload_on_cached_reruns(self):
        from streamlit.testing.v1 import AppTest
        from zodiac.models import load_checkpoint

        # The upload widget has no AppTest setter; supply its bytes at the UI boundary.
        # All model loading, preprocessing, inference, and button handling remain real.
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
        script = (
            "import paddle\npaddle.enable_static()\ntry:\n"
            + "\n".join("    " + line for line in source.splitlines())
            + "\nfinally:\n    paddle.disable_static()\n"
        )
        script_path = self.root / "test_app.py"
        script_path.write_text(script, encoding="utf-8")
        # Two independent synthetic checkpoint directories exercise the dual-model
        # UI and caches. Architecture output checks live in test_project.py.
        for name in ("resnet18_D", "vgg16_C"):
            target = self.root / "runs" / name
            shutil.copytree(self.checkpoint, target)
            from zodiac.common import read_json
            metadata = read_json(target / "metadata.json")
            metadata["smoke_only"] = False
            write_json(target / "metadata.json", metadata)
        with patch("zodiac.common.PROJECT_ROOT", self.root), \
             patch("streamlit.file_uploader", return_value=BytesIO(self.image.read_bytes())) as upload, \
             patch("zodiac.inference.load_checkpoint", wraps=load_checkpoint) as loader:
            app = AppTest.from_file(str(script_path), default_timeout=30).run()
            for _ in range(2):
                app.button[0].click().run()
                self.assertFalse(list(app.exception))
                self.assertFalse(list(app.error))
                self.assertEqual(len(app.subheader), 2)
                for heading in app.subheader:
                    self.assertIn(heading.value, [c["name_zh"] for c in load_classes(PROJECT_ROOT)])
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(len(app.tabs), 0)
            app.run()
            self.assertEqual(len(app.subheader), 2)
            self.assertEqual(loader.call_count, 2)
            changed_image = BytesIO()
            Image.new("RGB", (40, 32), "red").save(changed_image, format="PNG")
            upload.return_value = changed_image
            app.run()
            self.assertEqual(len(app.subheader), 0)


if __name__ == "__main__":
    unittest.main()
