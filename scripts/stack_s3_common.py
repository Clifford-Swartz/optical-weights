"""S3 immutable inputs, paths and atomic evidence writes."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from owc.layer_tiles import NAMES,INPUT_KEYS
from owc.stacked_layer import stack_manifest,projection_key
from owc.baselines import quantize_rtn

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers/stack_s3'
CONFIG=ROOT/'configs/stack_s3.json'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def config():return json.loads(CONFIG.read_text())
def hashes(paths):return {str(Path(p).relative_to(ROOT)):sha(p) for p in set(map(Path,paths))}
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)
def save_array(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp.npy');np.save(temporary,value);temporary.replace(path)
def save_torch(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.tmp');torch.save(value,temporary);temporary.replace(path)
def checked_sources(sources):
    for name,digest in sources.items():
        if sha(ROOT/name)!=digest:raise ValueError('changed S3 input '+name)
def inputs():
    value=json.loads((OUT/'inputs.json').read_text());checked_sources(value['source_sha256']);return value


def load_data():
    meta=inputs();p=config();weights={};reference={};cal={};validation={};acts={}
    for layer in p['physical_bank_order']:
        for name in NAMES:
            key=projection_key(layer,name);path=ROOT/meta['weights'][str(layer)][name]
            w=torch.load(path,map_location='cpu',weights_only=False)['W'].float()
            weights[key]=w.double().numpy();reference[key]=quantize_rtn(w,4,group_size=128).double().numpy()
            for split,begin,end,target in [('train',2304,4352,cal),('eval',1024,2048,validation)]:
                ck=(layer,INPUT_KEYS[name],split)
                if ck not in acts:acts[ck]=torch.load(ROOT/meta['acts'][str(layer)][INPUT_KEYS[name]][split],map_location='cpu',weights_only=False)['X'].float().double().numpy()
                target[key]=acts[ck][begin:end]
    rng=np.random.default_rng(114000);encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    sources=dict(meta['source_sha256']);sources.update(hashes([OUT/'inputs.json',CONFIG,Path(__file__),ROOT/'owc/stacked_layer.py',ROOT/'owc/packed_runtime.py',ROOT/'owc/source_routing.py',ROOT/'owc/baselines.py']))
    return dict(meta=meta,manifest=stack_manifest(meta['shapes'],p['physical_bank_order']),weights=weights,reference=reference,cal=cal,x=validation,encoder=encoder,sources=sources)
