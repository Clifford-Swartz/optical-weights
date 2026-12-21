"""Controlled pilot: geometry x noise-aware training, with physically explicit errors.

Pilot is not a manufacturing or full-matrix gate. Use --preset confirm for a
larger block, three independent compile seeds and 32 fresh device draws. Resume
is per completed design under a hashed experiment specification.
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
from owc.compile import compile_matrix
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.baselines import quantize_rtn
from owc.levers import fit_gain,relative_error,summarize_draws
from owc.buildability import geometry,noise_profile,physical_profile,conditions

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/system_levers'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    raise TypeError(type(x))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preset',choices=['pilot','confirm'],default='pilot');ap.add_argument('--device',default='cuda');ap.add_argument('--case',default=None);a=ap.parse_args()
    torch.set_num_threads(2);started=time.time()
    pilot=a.preset=='pilot';n=32 if pilot else 64;seeds=[0] if pilot else [0,1,2];draws=8 if pilot else 32
    steps=2000 if pilot else 3000;refine=400 if pilot else 600
    base=OpticsConfig(P=n,K=4,levels=16,pitch_wl=4.,oversample=2,pad_factor=2,d_rel=1.)
    spec=dict(preset=a.preset,n=n,seeds=seeds,draws=draws,steps=steps,refine_steps=refine,
              base=asdict(base),cases=conditions(),source_sha=sha(__file__),
              definitions_sha=sha(ROOT/'owc/buildability.py'),
              training_split=[0,2048],tuning_split=[2048,2304],calibration_split=[2304,2560],
              heldout_screen=['validation',0,1024],reserved_confirmation=['validation',1024,2048],
              severity=[0.,.25,.5,1.,2.])
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    runroot=ROOT/'runs/_buildability'/key;runroot.mkdir(parents=True,exist_ok=True);OUT.mkdir(exist_ok=True)
    W=torch.load(ROOT/'data/matrices/smollm2/L15_q_proj.pt',map_location='cpu',weights_only=False)['W'][:n,:n].float()
    train=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_train.pt',map_location='cpu',weights_only=False)['X'][:,:n].float()
    val=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_eval.pt',map_location='cpu',weights_only=False)['X'][:,:n].float()
    xt,tune,xc=train[:2048],train[2048:2304],train[2304:2560]
    xv=val[:1024];reserved=val[1024:2048]
    wc=W.double().numpy();cal=xc.double().numpy();ev=xv.double().numpy();target_cal=cal@wc.T;target_ev=ev@wc.T
    w4=quantize_rtn(W,4,group_size=128).double().numpy();e4=relative_error(ev@w4.T,target_ev)
    def C(system,draw=None):
        with torch.no_grad():return system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy().astype(np.complex128)
    def score(c):
        g=fit_gain((cal@c.T).real,target_cal);y=(ev@c.T).real
        return dict(error=relative_error(g*y,target_ev),gain=g,
                    eta_mode=float(np.sum(np.abs(ev@c.T)**2)/np.sum(ev**2)))
    result=dict(evidence='new_controlled_scalar_wave_pilot' if pilot else 'new_controlled_scalar_wave_screen',
                experiment_key=key,specification=spec,int4_error=e4,rows=[],
                data_sources={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'data/matrices/smollm2/L15_q_proj.pt',ROOT/'data/acts/smollm2/L15_attn_in_train.pt',ROOT/'data/acts/smollm2/L15_attn_in_eval.pt']},
                caveats=['Scalar thin-plate model; no thick-plate or hardware validation.',
                         'Pilot: one compile seed and eight device draws cannot establish robustness or production yield.',
                         'Error profiles are dimensional test hypotheses, not measured fabrication specifications.',
                         'No encoder, ADC or shot noise in this assay; it isolates the glass construction problem.',
                         'Noise-aware designs train on the absolute-error family. The relative-error family is an out-of-distribution stress test.',
                         'Only a small real matrix block is compiled. Full 576x576 confirmation remains a later test.',
                         'Reserved validation vectors are not scored in the screening table.'])
    def save():
        result['seconds']=time.time()-started;result['created_utc']=datetime.now(timezone.utc).isoformat()
        p=OUT/('buildability_pilot.json' if pilot else 'buildability_screen.json')
        p.write_text(json.dumps(result,indent=2,default=plain,allow_nan=False))
    print('SPEC',key,'matrix',n,'conditions',len(conditions()),'seeds',seeds,'draws',draws,flush=True)
    for condition in conditions():
        if a.case and condition['name']!=a.case:continue
        for seed in seeds:
            name=condition['name']+'_s'+str(seed);dest=runroot/name;dest.mkdir(exist_ok=True)
            done=dest/'result.json'
            if done.exists():
                row=json.loads(done.read_text());result['rows'].append(row);save();print('CACHED',name,flush=True);continue
            cfg=geometry(base,condition['scale'],condition['gap_strategy'])
            noise=noise_profile(base,cfg,'absolute',1.)
            cc=CompileConfig(objective='activation',steps=steps,batch=32,lr=.05,seed=seed,prune=False,
                             eval_every=steps,eval_samples=256,probe_chunk=8,checkpoint_every=0,
                             noise_train=condition['noise_aware'],refine_oversample=4,
                             refine_steps=refine,refine_batch=16)
            print('COMPILE',name,'pitch_um',cfg.pitch*1e6,'total_gap_mm',sum(cfg.gaps())*1e3,flush=True)
            compiled=compile_matrix(W,cfg,cc,X_train=xt,X_eval=tune,noise=noise,device=a.device,run_dir=dest,log=lambda msg:print(name,msg,flush=True))
            system=compiled.system
            clean=score(C(system))
            row=dict(condition=condition,seed=seed,geometry=dict(pitch_um=cfg.pitch*1e6,plate_width_mm=cfg.P*cfg.pitch*1e3,total_gap_mm=sum(cfg.gaps())*1e3),
                     training_noise=asdict(noise),physical_training_profile=physical_profile(cfg,noise),
                     compile_seconds=compiled.metrics['compile_seconds'],clean={**clean,'int4_ratio':clean['error']/e4},noise=[])
            for family in ('absolute','relative'):
                for severity in spec['severity']:
                    profile=noise_profile(base,cfg,family,severity);errors=[];frozen=[];eta=[]
                    for d in range(draws):
                        draw=sample_draw(profile,system,make_generator(10000+d))
                        cm=C(system,draw);s=score(cm);errors.append(s['error']);eta.append(s['eta_mode'])
                        frozen.append(relative_error(clean['gain']*(ev@cm.T).real,target_ev))
                    row['noise'].append(dict(family=family,severity=severity,physical_profile=physical_profile(cfg,profile),
                                              **summarize_draws(errors,e4),frozen_gain_median_ratio=float(np.median(frozen)/e4),
                                              eta_median=float(np.median(eta)),eta_p05=float(np.quantile(eta,.05))))
            # Finer-grid check of the SAME physical plate patterns, no retraining.
            fine=OpticalSystem(replace(cfg,oversample=8),N=n,M=n,device=a.device)
            with torch.no_grad():fine.stack.phases.copy_(system.stack.phases)
            fine_score=score(C(fine));row['fine_clean']={**fine_score,'int4_ratio':fine_score['error']/e4}
            profile=noise_profile(base,cfg,'absolute',1.)
            check_draw=sample_draw(profile,fine,make_generator(10000));check=score(C(fine,check_draw))
            row['fine_first_absolute_device']={**check,'int4_ratio':check['error']/e4}
            done.write_text(json.dumps(row,indent=2,allow_nan=False));result['rows'].append(row);save()
            corner=next(r for r in row['noise'] if r['family']=='absolute' and r['severity']==1.)
            print('RESULT',name,'clean_R',row['clean']['int4_ratio'],'corner_R',corner['median_ratio'],'p95',corner['p95_ratio'],'fine_R',row['fine_clean']['int4_ratio'],flush=True)
            del compiled,system,fine
            if torch.cuda.is_available():torch.cuda.empty_cache()
    save();print('FINISHED',a.preset,result['seconds'],flush=True)


if __name__=='__main__':main()
