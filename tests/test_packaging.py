import hashlib
import json
from pathlib import Path
import unittest
from zipfile import ZipFile

from scripts.package_checkpoint import package_checkpoint
from test_project import temporary_test_directory


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=temporary_test_directory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.source=self.root/'model'
        self.source.mkdir()
        self.meta={'model':'resnet18','smoke_only':False,'classes':[],
                   'config':{'epochs':5},'best_epoch':1,'best_valid_accuracy':0.75,
                   'best_valid_macro_f1':0.7,'training_samples':24,'validation_samples':12}
        self.write_meta()
        (self.source/'best.pdparams').write_bytes(b'test checkpoint')
        (self.source/'history.csv').write_text('epoch,valid_accuracy\n1,0.75\n')

    def write_meta(self):
        (self.source/'metadata.json').write_text(json.dumps(self.meta))

    def test_snapshot_preserves_pair_and_hash(self):
        destination=self.root/'bundle.zip'
        package_checkpoint(self.source,destination)
        with ZipFile(destination) as z:
            self.assertEqual(z.read('model/best.pdparams'),b'test checkpoint')
            self.assertEqual(json.loads(z.read('model/metadata.json')),self.meta)
            snapshot=json.loads(z.read('model/snapshot.json'))
            self.assertIn('not_marked_complete',snapshot['status'])
            self.assertFalse(snapshot['test_evaluated_for_release'])
            self.assertNotIn('source_path',snapshot)
        self.assertEqual(destination.with_suffix('.zip.sha256').read_text().split()[0],hashlib.sha256(destination.read_bytes()).hexdigest())

    def test_smoke_checkpoint_not_published_by_default(self):
        self.meta['smoke_only']=True
        self.write_meta()
        with self.assertRaisesRegex(ValueError,'smoke'):
            package_checkpoint(self.source,self.root/'smoke.zip')

    def test_existing_package_not_overwritten(self):
        destination=self.root/'existing.zip'
        destination.write_bytes(b'existing')
        with self.assertRaises(FileExistsError):
            package_checkpoint(self.source,destination)
        self.assertEqual(destination.read_bytes(),b'existing')

    def test_completed_model_includes_saved_test_summary_and_hashes(self):
        self.meta['training_seconds']=5
        self.write_meta()
        metrics={'split':'test','smoke_only':False,'samples':12,'accuracy':0.75,
                 'macro_precision':0.7,'macro_recall':0.8,'macro_f1':0.74}
        evaluation=self.source/'evaluation_test'
        evaluation.mkdir()
        (evaluation/'metrics.json').write_text(json.dumps(metrics))
        destination=self.root/'final.zip'
        snapshot=package_checkpoint(self.source,destination,include_test_results=True)
        self.assertTrue(snapshot['test_evaluated_for_release'])
        self.assertEqual(snapshot['test_metrics']['accuracy'],0.75)
        with ZipFile(destination) as archive:
            self.assertEqual(json.loads(archive.read('model/evaluation_test/metrics.json')),metrics)
            for line in archive.read('model/SHA256SUMS.txt').decode().splitlines():
                digest,name=line.split('  ',1)
                self.assertEqual(hashlib.sha256(archive.read('model/'+name)).hexdigest(),digest)
            self.assertIn('Saved final test results',archive.read('model/MODEL_README.md').decode())
