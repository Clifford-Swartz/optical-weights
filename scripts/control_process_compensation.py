"""A matched control separates known-process compensation from random robustness.

Only the expected edge rounding is included during training. Geometry, seeds,
data splits and optimization budgets match the larger-block confirmation.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig,CompileConfig
from owc.compile import compile_matrix
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.baselines import quantize_rtn
from owc.levers import fit_gain,relative_error,summarize_draws
from owc.tolerances import combined_profile

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[0]);ap.add_argument('--device',default='cuda')
    a=ap.parse_args();torch.set_num_threads(2);start=time.time()
    source=OUT/'construction_confirm_64.json';comparison=json.loads(source.read_text());spec=comparison['specification']
    n=spec['n'];cfg=OpticsConfig(**spec['optics']);noise=NoiseConfig(**spec['noise'])
    known=NoiseConfig(edge_rounding=noise.edge_rounding,edge_model=noise.edge_model)
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    specification=dict(comparison_key=comparison['experiment_key'],seeds=a.seeds,n=n,
                       budget=dict(steps=spec['steps'],refine_steps=spec['refine_steps']),
                       source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'owc/compile.py',ROOT/'owc/tolerances.py',source,wp,tp,vp]})
    key=hashlib.sha256(json.dumps(specification,sort_keys=True).encode()).hexdigest()[:12]
    run=ROOT/'runs/_process_control'/key;run.mkdir(parents=True,exist_ok=True)
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'][:n,:n].float()
    train=torch.load(tp,map_location='cpu',weights_only=False)['X'][:,:n].float()
    cal=train[2304:2560].double().numpy();wc=W.double().numpy();tc=cal@wc.T
    ev=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048,:n].double().numpy();target=ev@wc.T
    w4=quantize_rtn(W,4,group_size=128).double().numpy();e4=relative_error(ev@w4.T,target)
    result=dict(evidence='known_edge_process_only_training_control',experiment_key=key,specification=specification,rows=[],
                caveats=['A single matched compile seed is a diagnostic control, not an independent replication study.',
                         'No encoder, detector or photon errors in this control.'])
    def C(system,draw):
        with torch.no_grad():return system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy().astype(np.complex128)
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
        (OUT/'construction_process_control_64.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for seed in a.seeds:
        dest=run/f'process_s{seed}';dest.mkdir(exist_ok=True);done=dest/'result.json'
        if done.exists():result['rows'].append(json.loads(done.read_text()));save();continue
        cc=CompileConfig(objective='activation',steps=spec['steps'],batch=32,lr=.05,seed=seed,prune=False,
                         eval_every=spec['steps'],eval_samples=256,probe_chunk=8,checkpoint_every=0,
                         noise_train=True,refine_oversample=4,refine_steps=spec['refine_steps'],refine_batch=16)
        compiled=compile_matrix(W,cfg,cc,X_train=train[:2048],X_eval=train[2048:2304],noise=known,
                                device=a.device,run_dir=dest,log=lambda s:print('process_s'+str(seed),s,flush=True))
        state={k:v.detach().cpu().clone() for k,v in compiled.system.state_dict().items()};del compiled
        row=dict(seed=seed,policy='Known edge process only',evaluations=[])
        for os in [4,8]:
            system=OpticalSystem(replace(cfg,oversample=os),N=n,M=n,device=a.device)
            system.load_state_dict(state,strict=True);system.set_quant_beta(1.)
            c0=C(system,sample_draw(known,system,make_generator(50000)));g0=fit_gain((cal@c0.T).real,tc)
            for multiplier in spec['compound_multipliers']:
                errors=[];frozen=[];eta=[];matrices=[]
                for d in range(1 if multiplier==0 else spec['draws']):
                    c=c0 if multiplier==0 else C(system,sample_draw(combined_profile(noise,multiplier),system,make_generator(50000+d)))
                    gain=fit_gain((cal@c.T).real,tc);y=(ev@c.T).real
                    errors.append(relative_error(gain*y,target));frozen.append(relative_error(g0*y,target))
                    eta.append(float(np.sum(np.abs(ev@c.T)**2)/np.sum(ev**2)));matrices.append(c.astype(np.complex64))
                np.savez_compressed(dest/f'C_os{os}_errors{multiplier:g}.npz',C=np.stack(matrices))
                item=dict(oversample=os,multiplier=multiplier,**summarize_draws(errors,e4),
                          frozen_gain_median_ratio=float(np.median(frozen)/e4),eta_median=float(np.median(eta)))
                row['evaluations'].append(item)
                print('EVAL process',seed,os,multiplier,'R',round(item['median_ratio'],4),'p95',round(item['p95_ratio'],4),flush=True)
            del system
            if torch.cuda.is_available():torch.cuda.empty_cache()
        done.write_text(json.dumps(row,indent=2));result['rows'].append(row);save()
    save();print('FINISHED process control',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
