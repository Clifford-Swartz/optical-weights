"""Independent-seed larger-block confirmation, with fixed physical error units.

This is a prespecified comparison, not a search over validation performance.
Use train[0:2048] to optimize, train[2048:2304] only for compiler diagnostics,
train[2304:2560] to calibrate, and validation[1024:2048] for confirmation.
All designs get the same budget and physical errors as the 32x32 pilot.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig,CompileConfig
from owc.system import OpticalSystem
from owc.compile import compile_matrix
from owc.noise import sample_draw,make_generator
from owc.baselines import quantize_rtn
from owc.levers import fit_gain,relative_error,summarize_draws
from owc.buildability import geometry,noise_profile,physical_profile
from owc.tolerances import combined_profile

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=64);ap.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    ap.add_argument('--draws',type=int,default=16);ap.add_argument('--device',default='cuda')
    ap.add_argument('--steps',type=int,default=3000);ap.add_argument('--refine-steps',type=int,default=600)
    a=ap.parse_args();torch.set_num_threads(2);start=time.time()
    if a.n<16 or a.n>576 or len(a.seeds)!=len(set(a.seeds)) or a.draws<2:raise ValueError('invalid confirmation settings')
    reference=OpticsConfig(P=32,K=4,pitch_wl=4,levels=16,oversample=2,d_rel=1)
    cfg=geometry(replace(reference,P=a.n),4,'quadratic')
    noise=noise_profile(reference,cfg,'absolute',1)
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    sources=[Path(__file__),ROOT/'owc/tolerances.py',ROOT/'owc/buildability.py',ROOT/'owc/compile.py',
             ROOT/'owc/noise.py',ROOT/'owc/system.py',ROOT/'owc/propagate.py',ROOT/'owc/config.py',wp,tp,vp]
    spec=dict(n=a.n,seeds=a.seeds,draws=a.draws,steps=a.steps,refine_steps=a.refine_steps,
              optics=asdict(cfg),noise=asdict(noise),physical_errors=physical_profile(cfg,noise),
              validation_vectors=[1024,2048],calibration_vectors=[2304,2560],
              training_vectors=[0,2048],tuning_vectors=[2048,2304],eval_oversample=[4,8],
              compound_multipliers=[0.,.5,1.,2.],device_seed_start=50000,
              source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources})
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    run=ROOT/'runs/_construction_confirm'/key;run.mkdir(parents=True,exist_ok=True)
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'][:a.n,:a.n].float()
    train=torch.load(tp,map_location='cpu',weights_only=False)['X'][:,:a.n].float()
    ev=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048,:a.n].double().numpy()
    cal=train[2304:2560].double().numpy();wc=W.double().numpy();target=ev@wc.T;tc=cal@wc.T
    w4=quantize_rtn(W,4,group_size=128).double().numpy();e4=relative_error(ev@w4.T,target)
    result=dict(evidence='independent_compile_seeds_larger_block_confirmation',experiment_key=key,
                specification=spec,int4_error=e4,rows=[],
                caveats=['64x64 confirmation does not establish full 576x576 or full-model performance.',
                         'Three compile seeds and sixteen devices per condition are descriptive, not production yield.',
                         'Construction errors are test hypotheses held fixed in physical units as size changes.',
                         'Two solver grids check resolution sensitivity, not complete numerical convergence.',
                         'Encoder, ADC, photon and thick-plate effects remain excluded.'])
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
        (OUT/f'construction_confirm_{a.n}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    def C(system,draw):
        with torch.no_grad():return system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy().astype(np.complex128)
    print('SPEC',key,'n',a.n,'seeds',a.seeds,'physical errors',spec['physical_errors'],flush=True)
    for seed in a.seeds:
        for aware in [False,True]:
            name=f"{'robust' if aware else 'clean'}_s{seed}";dest=run/name;dest.mkdir(exist_ok=True)
            done=dest/'result.json'
            if done.exists():result['rows'].append(json.loads(done.read_text()));save();print('CACHED',name,flush=True);continue
            cc=CompileConfig(objective='activation',steps=a.steps,batch=32,lr=.05,seed=seed,prune=False,
                             eval_every=a.steps,eval_samples=256,probe_chunk=8,checkpoint_every=0,
                             noise_train=aware,refine_oversample=4,refine_steps=a.refine_steps,refine_batch=16)
            compiled=compile_matrix(W,cfg,cc,X_train=train[:2048],X_eval=train[2048:2304],noise=noise,
                                    device=a.device,run_dir=dest,log=lambda s:print(name,s,flush=True))
            state={k:v.detach().cpu().clone() for k,v in compiled.system.state_dict().items()}
            del compiled
            row=dict(seed=seed,noise_aware=aware,checkpoint=str((dest/'refine/ckpt.pt').relative_to(ROOT)),
                     geometry=dict(pitch_um=cfg.pitch*1e6,plate_width_mm=cfg.P*cfg.pitch*1e3,total_gap_mm=sum(cfg.gaps())*1e3),evaluations=[])
            for os in spec['eval_oversample']:
                system=OpticalSystem(replace(cfg,oversample=os),N=a.n,M=a.n,device=a.device)
                system.load_state_dict(state,strict=True);system.set_quant_beta(1.)
                c0=C(system,sample_draw(combined_profile(noise,0),system,make_generator(50000)))
                g0=fit_gain((cal@c0.T).real,tc)
                for multiplier in spec['compound_multipliers']:
                    profile=combined_profile(noise,multiplier);errors=[];frozen=[];eta=[];matrices=[]
                    for d in range(1 if multiplier==0 else a.draws):
                        c=c0 if multiplier==0 else C(system,sample_draw(profile,system,make_generator(50000+d)))
                        gain=fit_gain((cal@c.T).real,tc);y=(ev@c.T).real
                        errors.append(relative_error(gain*y,target));frozen.append(relative_error(g0*y,target))
                        eta.append(float(np.sum(np.abs(ev@c.T)**2)/np.sum(ev**2)))
                        matrices.append(c.astype(np.complex64))
                    np.savez_compressed(dest/f'C_os{os}_errors{multiplier:g}.npz',C=np.stack(matrices))
                    item=dict(oversample=os,multiplier=multiplier,**summarize_draws(errors,e4),
                              frozen_gain_median_ratio=float(np.median(frozen)/e4),
                              eta_median=float(np.median(eta)),device_ratios=[float(e/e4) for e in errors])
                    row['evaluations'].append(item)
                    print('EVAL',name,'os',os,'errors',multiplier,'R',round(item['median_ratio'],4),'p95',round(item['p95_ratio'],4),flush=True)
                del system
                if torch.cuda.is_available():torch.cuda.empty_cache()
            done.write_text(json.dumps(row,indent=2));result['rows'].append(row);save()
    save();print('FINISHED',key,'seconds',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
