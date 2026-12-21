"""Frozen-plate resolution and padding controls, matched devices and inputs.

Finer sample spacing and a wider computational window test different numerical
errors. Neither substitutes for a thick-plate Maxwell calculation.
"""
from __future__ import annotations
from dataclasses import replace
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.baselines import quantize_rtn
from owc.levers import fit_gain,relative_error,summarize_draws
from owc.tolerances import combined_profile

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2);start=time.time();path=OUT/'construction_confirm_64.json'
    confirmation=json.loads(path.read_text());spec=confirmation['specification'];cfg=OpticsConfig(**spec['optics'])
    if len(confirmation['rows'])!=6:raise ValueError('larger-block confirmation must finish first')
    checkpoint=ROOT/'runs/_construction_confirm'/confirmation['experiment_key']/'robust_s0/refine/ckpt.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)['system'];noise=NoiseConfig(**spec['noise']);n=spec['n']
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'][:n,:n].float();w=W.double().numpy()
    cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:2560,:n].double().numpy()
    ev=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048,:n].double().numpy();tc=cal@w.T;target=ev@w.T
    w4=quantize_rtn(W,4,group_size=128).double().numpy();e4=relative_error(ev@w4.T,target)
    configs=[(8,2),(16,2),(8,4)]
    result=dict(evidence='frozen_64x64_resolution_and_computational_window_control',rows=[],n=n,
                specification=dict(configurations=configs,seed=0,draws=8,multipliers=[0.,.5,1.],
                                   source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),path,checkpoint,ROOT/'owc/system.py',ROOT/'owc/propagate.py',ROOT/'owc/noise.py',wp,tp,vp]}),
                caveats=['One robust compile seed; eight matched devices for a numerical control, not production statistics.',
                         'No retraining when grid resolution or computational padding changes.',
                         'Changing padding also changes the numerical band limit; nonconvergence requires resolving the propagation model.',
                         'Scalar thin-plate optics excludes thickness, polarization and multiple reflections.'])
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
        (OUT/'construction_resolution.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for os,pad in configs:
        system=OpticalSystem(replace(cfg,oversample=os,pad_factor=pad),N=n,M=n,device='cuda')
        system.load_state_dict(state,strict=True);system.set_quant_beta(1.)
        for multiplier in [0.,.5,1.]:
            errors=[];eta=[]
            for d in range(1 if multiplier==0 else 8):
                draw=sample_draw(combined_profile(noise,multiplier),system,make_generator(50000+d))
                with torch.no_grad():c=system.effective_matrix(draw,complex=True,chunk=4).cpu().numpy().astype(np.complex128)
                gain=fit_gain((cal@c.T).real,tc);y=(ev@c.T).real
                errors.append(relative_error(gain*y,target));eta.append(float(np.sum(np.abs(ev@c.T)**2)/np.sum(ev**2)))
            row=dict(oversample=os,pad_factor=pad,grid_side=system.cfg.n,multiplier=multiplier,
                     **summarize_draws(errors,e4),eta_median=float(np.median(eta)),device_ratios=[float(e/e4) for e in errors])
            result['rows'].append(row);save()
            print('GRID',os,pad,'errors',multiplier,'R',round(row['median_ratio'],4),'p95',round(row['p95_ratio'],4),flush=True)
        del system
        if torch.cuda.is_available():torch.cuda.empty_cache()
    save();print('FINISHED resolution',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
