"""Check the archive and replay all seven maps under both frozen receivers."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import torch
from owc.layer_tiles import NAMES,INPUT_KEYS
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);package=json.loads((OUT/'layer_package.json').read_text());base=ROOT/package['bundle']
    manifest=json.loads((base/'manifest.json').read_text());archive=ROOT/package['archive']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==package['sha256']
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name,digest in manifest['files'].items():
            assert hashlib.sha256((base/name).read_bytes()).hexdigest()==digest
            assert hashlib.sha256(z.read('candidate-l1/'+name)).hexdigest()==digest
    levels=np.load(base/'phase_levels.npy');C=np.load(base/'assembled_C.npy')
    assert levels.shape==(864,4,64,64) and levels.dtype==np.uint8 and levels.max()<16
    assert C.shape==(864,64,64) and np.isfinite(C).all()
    sys.path.insert(0,str(base));from load_runtime import load_modules
    rows=[]
    for receiver,file in [('primary','layer_audit_os8.json'),('receiver_option','layer_receiver_variant.json')]:
        reference=json.loads((OUT/file).read_text());modules=load_modules(receiver=receiver,seed=182000)
        for name in NAMES:
            assert not any('digital_weight' in key for key in modules[name].state_dict())
            x=torch.load(ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[name]}_eval.pt',map_location='cpu',weights_only=False)['X'][1024:2048].float()
            W=torch.load(ROOT/f'data/matrices/smollm2/L15_{name}.pt',map_location='cpu',weights_only=False)['W'].float()
            target=x.double().numpy()@W.double().numpy().T;e4=relative_error(x.double().numpy()@quantize_rtn(W,4,group_size=128).double().numpy().T,target)
            with torch.no_grad():ratio=relative_error(modules[name](x).double().numpy(),target)/e4
            expected=next(r for r in reference['matrix_rows'] if r['name']==name)['dynamic_repeat_ratios'][0]
            assert abs(ratio-expected)<1e-7,(receiver,name,ratio,expected)
            rows.append(dict(receiver=receiver,name=name,int4_ratio=ratio,expected_ratio=expected,absolute_difference=abs(ratio-expected)))
    sources=[Path(__file__),OUT/'layer_package.json',base/'manifest.json',base/'load_runtime.py',base/'runtime.py',base/'projection_runtime.py']
    result=dict(candidate='L1',archive_crc_and_hashes_pass=True,phase_masks=864,projection_replays=14,
                maximum_ratio_difference=max(r['absolute_difference'] for r in rows),rows=rows,hardware_measurements=0,
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (OUT/'layer_package_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
