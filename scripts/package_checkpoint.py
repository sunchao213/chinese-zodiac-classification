"""Build a portable, hashed snapshot without exposing data, credentials or machine paths."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from zodiac.common import read_json,write_json


def package_checkpoint(source, destination, allow_smoke=False):
    source=Path(source).resolve()
    destination=Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    meta_bytes=(source/'metadata.json').read_bytes()
    meta=json.loads(meta_bytes.decode('utf-8-sig'))
    if meta['smoke_only'] and not allow_smoke:
        raise ValueError('Refusing to publish a smoke model as trained weights')
    weights_path=source/'best.pdparams'
    before=weights_path.stat()
    weights=weights_path.read_bytes()
    history=(source/'history.csv').read_bytes() if (source/'history.csv').exists() else b''
    after=weights_path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or (source/'metadata.json').read_bytes()!=meta_bytes:
        raise RuntimeError('Checkpoint changed while snapshotting; retry after the current save finishes')
    with __import__('io').StringIO(history.decode('utf-8-sig')) as f:
        records=list(csv.DictReader(f)) if history else []
    status='training_complete' if 'training_seconds' in meta else 'best_checkpoint_snapshot_training_not_marked_complete'
    snapshot={'model':meta['model'],'status':status,'smoke_only':meta['smoke_only'],
              'best_epoch':meta['best_epoch'],'best_valid_accuracy':meta['best_valid_accuracy'],
              'best_valid_macro_f1':meta['best_valid_macro_f1'],
              'epochs_in_history':len(records),'planned_epochs':meta['config']['epochs'],
              'training_samples':meta['training_samples'],'validation_samples':meta['validation_samples'],
              'test_evaluated_for_release':False,
              'files':{}}
    contents={'best.pdparams':weights,'metadata.json':meta_bytes,'classes.json':json.dumps(meta['classes'],ensure_ascii=False,indent=2).encode('utf-8')}
    if history:
        contents['history.csv']=history
    note=f'''# Shared model checkpoint

Model: {meta['model']}
Best epoch: {meta['best_epoch']}
Validation accuracy: {meta['best_valid_accuracy']:.6%}
Validation Macro F1: {meta['best_valid_macro_f1']:.6f}
Snapshot status: {status}
Recorded epochs: {len(records)} / planned {meta['config']['epochs']}

This is a snapshot of the best saved checkpoint. Validation accuracy is not test accuracy.
No final test set was evaluated for this release. Weights and metadata must stay together.
This package supports prediction; optimizer state for exact training resumption is not included.

Extract this directory into the cloned repository's runs/ folder, install requirements.txt, then:
python -m zodiac predict --checkpoint runs/{source.name} --image YOUR_IMAGE.jpg
python -m streamlit run app.py

Verify each extracted file using SHA256SUMS.txt. Source images and login credentials are not included.
'''
    contents['MODEL_README.md']=note.encode('utf-8')
    for name,data in contents.items():
        snapshot['files'][name]={'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
    contents['snapshot.json']=json.dumps(snapshot,ensure_ascii=False,indent=2).encode('utf-8')
    contents['SHA256SUMS.txt']=''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name,data in contents.items()).encode('ascii')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(destination,'w',compression=ZIP_DEFLATED,compresslevel=1) as z:
        for name,data in contents.items():
            z.writestr(f'{source.name}/{name}',data)
    with ZipFile(destination) as z:
        if z.testzip() is not None:
            raise RuntimeError('Archive integrity check failed')
        for name,data in contents.items():
            if z.read(f'{source.name}/{name}')!=data:
                raise RuntimeError('Archive contents mismatch')
    digest=hashlib.sha256(destination.read_bytes()).hexdigest()
    destination.with_suffix(destination.suffix+'.sha256').write_text(f'{digest}  {destination.name}\n',encoding='ascii')
    print(json.dumps({'archive':str(destination),'sha256':digest,**{k:v for k,v in snapshot.items() if k!='files'}},ensure_ascii=False,indent=2))
    return snapshot


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='打包模型权重与配套标签、预处理配置供组员下载')
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--allow-smoke',action='store_true')
    args=parser.parse_args()
    package_checkpoint(args.checkpoint,args.output,args.allow_smoke)
