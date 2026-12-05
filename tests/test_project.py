import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from zodiac.common import PROJECT_ROOT, load_classes
from zodiac.data import read_records, preprocess, fingerprint
from zodiac.metrics import classification_metrics
from zodiac.cli import check_dataset


def temporary_test_directory():
    # Always stay on the project's drive, regardless of the caller's TEMP setting.
    base=PROJECT_ROOT/".cache"/"test-tmp"
    base.mkdir(parents=True,exist_ok=True)
    return tempfile.TemporaryDirectory(dir=base)


def create_dataset(root):
    classes=json.loads((PROJECT_ROOT/"classes.json").read_text(encoding="utf-8"))
    (root/"classes.json").write_text(json.dumps(classes,ensure_ascii=False),encoding="utf-8")
    for index,split in enumerate(["train","valid","test"]):
        lines=[]
        for cls in classes:
            directory=root/split/cls["folder"]
            directory.mkdir(parents=True)
            Image.new("RGB",(40,32),(cls["id"]*17,index*75,120)).save(directory/"sample.png")
            lines.append(f"{split}/{cls['folder']}/sample.png\t{cls['id']}\n")
        (root/f"{split}.txt").write_text(''.join(lines),encoding="utf-8")
    return root


class DataAndMetricTests(unittest.TestCase):
    def setUp(self):
        self.temp=temporary_test_directory()
        self.addCleanup(self.temp.cleanup)
        self.root=create_dataset(Path(self.temp.name))

    def test_mapping_is_not_alphabetical(self):
        records=read_records(self.root,"train",load_classes(self.root))
        self.assertEqual(dict(records)["train/dog/sample.png"],10)
        self.assertEqual(dict(records)["train/rat/sample.png"],0)

    def test_label_mismatch_rejected(self):
        path=self.root/"train.txt"
        path.write_text(path.read_text().replace("train/dog/sample.png\t10","train/dog/sample.png\t0"))
        with self.assertRaisesRegex(ValueError,"mismatch"):
            read_records(self.root,"train")

    def test_parent_path_rejected(self):
        (self.root/"valid.txt").write_text("../escape.png\t0\n",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"Unsafe"):
            read_records(self.root,"valid")

    def test_validation_processing_deterministic(self):
        im=Image.new("RGB",(100,50),(50,70,90))
        left=preprocess(im,size=32)
        self.assertEqual(left.shape,(3,32,32))
        self.assertEqual(left.dtype,np.float32)
        self.assertTrue(np.array_equal(left,preprocess(im,size=32)))

    def test_training_fingerprint_excludes_test(self):
        classes=load_classes(self.root)
        before=fingerprint(self.root,classes)
        Image.new("RGB",(40,32),"red").save(self.root/"test/dog/sample.png")
        self.assertEqual(fingerprint(self.root,classes),before)
        Image.new("RGB",(40,32),"red").save(self.root/"valid/dog/sample.png")
        self.assertNotEqual(fingerprint(self.root,classes),before)

    def test_cross_split_duplicate_fails(self):
        (self.root/"test/dog/sample.png").write_bytes((self.root/"train/dog/sample.png").read_bytes())
        output=self.root/"audit.json"
        with self.assertRaisesRegex(SystemExit,"failed"):
            check_dataset(self.root,output,check_images=True)
        report=json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(report["cross_split_exact_duplicates"]),1)

    def test_metrics_hand_calculated(self):
        classes=[{"id":0,"folder":"a","name_zh":"甲"},{"id":1,"folder":"b","name_zh":"乙"}]
        result=classification_metrics([0,0,1,1],[0,1,1,1],classes)
        self.assertEqual(result["confusion_matrix"],[[1,1],[0,2]])
        self.assertEqual(result["accuracy"],0.75)
        self.assertAlmostEqual(result["macro_f1"],(2/3+0.8)/2)

    def test_zero_prediction_class_has_finite_metrics(self):
        classes=[{"id":i,"folder":str(i),"name_zh":str(i)} for i in range(2)]
        result=classification_metrics([0,1],[0,0],classes)
        self.assertEqual(result["per_class"][1]["precision"],0)
        self.assertTrue(np.isfinite(result["macro_f1"]))


@unittest.skipUnless(importlib.util.find_spec("paddle") is not None,"PaddlePaddle is not installed")
class ModelTests(unittest.TestCase):
    def test_resnet18_outputs_twelve_logits(self):
        self.check_output("resnet18")

    def test_vgg16_outputs_twelve_logits(self):
        self.check_output("vgg16")

    def check_output(self,name):
        import paddle
        from zodiac.models import build_model
        paddle.set_device("cpu")
        model=build_model(name,pretrained=False)
        model.eval()
        with paddle.no_grad():
            logits=model(paddle.zeros([2,3,32,32]))
        self.assertEqual(list(logits.shape),[2,12])
        self.assertTrue(np.isfinite(logits.numpy()).all())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib") is not None,"matplotlib is not installed")
    def test_train_save_reload_and_test_guard(self):
        from zodiac.engine import train,evaluate
        from zodiac.inference import Predictor
        with temporary_test_directory() as tmp:
            root=Path(tmp)/"dataset"
            root.mkdir()
            create_dataset(root)
            output=Path(tmp)/"run"
            meta=train({"model":"resnet18","pretrained":False,"epochs":1,"batch_size":4,
                        "image_size":32,"device":"cpu"},root,output,limit_per_class=1)
            self.assertTrue(meta["smoke_only"])
            self.assertEqual(meta["best_epoch"],1)
            self.assertTrue((output/"best.pdparams").is_file())
            self.assertFalse((output/"evaluation_test").exists())
            first=Predictor(output).predict(root/"valid/dog/sample.png")
            second=Predictor(output).predict(root/"valid/dog/sample.png")
            self.assertEqual(first,second)
            self.assertEqual(len(first),3)
            with self.assertRaisesRegex(ValueError,"smoke checkpoint"):
                evaluate(output,root,"test")
            with self.assertRaisesRegex(FileExistsError,"overwrite"):
                train({"epochs":1},root,output)


if __name__=="__main__":
    unittest.main()
