"""Training-tune diagnosis of the mixed-projection mask pilot and its I/O floor."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration,encode
from owc.baselines import quantize_rtn
from owc.levers import relative_error
from owc.layer_tiles import INPUT_KEYS
from compile_decoder_tiles import load_inputs

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);weights,acts=load_inputs();study=json.loads((OUT/'layer_compiler_pilot.json').read_text())
    run=ROOT/'runs/_decoder_tiles'/study['experiment_key'];rng=np.random.default_rng(114000)
    enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02);settings=BlockSettings()
    clean=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
    sources=[Path(__file__),OUT/'layer_compiler_pilot.json'];rows=[]
    for t in study['tiles']:
        i,n,r,c=t['id'],t['name'],t['row'],t['col'];W=weights[n];wt=W[r:r+64,c:c+64].double().numpy()
        w4=quantize_rtn(W,4,group_size=128)[r:r+64,c:c+64].double().numpy()
        X=acts[INPUT_KEYS[n]];cal=X[2304:4352,c:c+64].double().numpy();x=X[2048:2304,c:c+64];target=x.double().numpy()@wt.T
        e4=relative_error(x.double().numpy()@w4.T,target);path=run/f'C_os8_tile{i}.npy';C=np.load(path);sources.append(path)
        row=dict(tile_id=i,name=n,int4_error=e4,tune_target_energy=float(np.mean(target**2)))
        choices=[('constructed_glass',C,np.ones(64),clean),('ideal_io',wt/np.linalg.norm(wt),enc,settings),
                 ('glass_io',C,enc,settings),('glass_io_clip12',C,enc,replace(settings,adc_clip_rms=12)),
                 ('glass_io_clip16',C,enc,replace(settings,adc_clip_rms=16)),
                 ('glass_io_adc10_clip16',C,enc,replace(settings,adc_bits=10,adc_clip_rms=16))]
        for label,cm,encoder,s in choices:
            f=factory_calibration(cm,encoder,cal,cal@wt.T,s);b=FrozenOpticalBlock(cm,encoder,f,s,seed=175000+i)
            with torch.no_grad():row[label+'_ratio']=relative_error(b(x).double().numpy(),target)/e4
        f=factory_calibration(C,enc,cal,cal@wt.T,settings);m=(encode(x.double(),8).numpy()*enc)@C.T
        row['pre_noise_tune_clip_fraction']=float(np.mean(np.abs(m.real)>f['adc_limit']))
        rows.append(row);print(json.dumps(row),flush=True)
    result=dict(evidence='training_tune_only_pilot_io_decomposition',rows=rows,
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (OUT/'layer_pilot_diagnosis.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
