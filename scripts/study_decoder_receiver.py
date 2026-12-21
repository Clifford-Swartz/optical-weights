"""Training-tune full-projection receiver controls with ideal passive transfers.

This isolates the receiver's lower error bound; no new glass is claimed. All
factory quantities remain training-calibration values. Range choices are an
explicit sweep, not a fitted post-sum correction.
"""
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.projection import TileProjection
from owc.layer_tiles import NAMES,INPUT_KEYS,tile_manifest
from owc.baselines import quantize_rtn
from owc.levers import relative_error
from compile_decoder_tiles import load_inputs

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);weights,acts=load_inputs();rng=np.random.default_rng(114000)
    encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    manifest=tile_manifest({n:list(w.shape) for n,w in weights.items()});s=BlockSettings();rows=[]
    choices=[s,replace(s,adc_clip_rms=16),replace(s,adc_bits=10,adc_clip_rms=16),replace(s,adc_bits=10,adc_clip_rms=32),
             replace(s,adc_bits=12,adc_clip_rms=32)]
    for name in NAMES:
        W=weights[name];X=acts[INPUT_KEYS[name]];cal=X[2304:4352].double().numpy();x=X[2048:2304].float()
        target=x.double().numpy()@W.double().numpy().T;e4=relative_error(x.double().numpy()@quantize_rtn(W,4,group_size=128).double().numpy().T,target)
        for settings in choices:
            blocks=[];boxes=[]
            for t in [t for t in manifest if t['name']==name]:
                r,c=t['row'],t['col'];wt=W[r:r+64,c:c+64].double().numpy();C=wt/np.linalg.norm(wt);ct=cal[:,c:c+64]
                factory=factory_calibration(C,encoder,ct,ct@wt.T,settings)
                blocks.append(FrozenOpticalBlock(C,encoder,factory,settings,seed=190000+t['id']));boxes.append((r,c,64,64))
            m,n=W.shape;module=TileProjection(blocks,boxes,n,m)
            with torch.no_grad():err=relative_error(module(x).double().numpy(),target)
            row=dict(name=name,input_bits=settings.input_bits,adc_bits=settings.adc_bits,adc_clip_rms=settings.adc_clip_rms,
                     int4_error=e4,error=err,int4_ratio=err/e4)
            rows.append(row);print('RECEIVER',json.dumps(row),flush=True)
    sources=[Path(__file__),ROOT/'owc/candidate.py',ROOT/'owc/projection.py',ROOT/'owc/layer_tiles.py',ROOT/'owc/baselines.py']
    sources += [ROOT/f'data/matrices/smollm2/L15_{n}.pt' for n in NAMES]
    sources += [ROOT/f'data/acts/smollm2/L15_{k}_train.pt' for k in acts]
    result=dict(evidence='ideal_transfer_training_tune_receiver_sweep',settings_base=asdict(s),calibration=[2304,4352],tune=[2048,2304],rows=rows,
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (OUT/'layer_receiver_controls.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
