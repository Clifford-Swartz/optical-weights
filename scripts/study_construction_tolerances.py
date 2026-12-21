"""Predeclared factor sweeps and reserved-input confirmation of a frozen pilot.

No training or design selection uses these observations. A manufactured nominal
has the expected rounded edges; other construction errors are zero. Report
factory-calibrated and nominal-gain-frozen errors separately. All Python in WSL.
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
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.baselines import quantize_rtn
from owc.levers import fit_gain,relative_error,summarize_draws
from owc.buildability import geometry,physical_profile
from owc.tolerances import FACTORS,isolated_profile,combined_profile,sampled_pass_bracket

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
MAGNITUDES={'etch_sigma':('Etch phase σ','rad',lambda c,n:n.etch_sigma),
            'level_offset':('Etch-level offset bound','rad',lambda c,n:n.level_offset),
            'shift_px':('Lateral shift bound / axis','µm',lambda c,n:n.shift_px*c.pitch*1e6),
            'rotation_mrad':('Rotation bound','mrad',lambda c,n:n.rotation_mrad),
            'gap_rel':('Gap error bound','µm',lambda c,n:n.gap_rel*c.gaps()[0]*1e6),
            'wavelength_drift':('Wavelength drift bound','nm',lambda c,n:n.wavelength_drift*1e9),
            'edge_rounding':('Edge smoothing σ','µm',lambda c,n:n.edge_rounding*c.pitch*1e6)}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda');ap.add_argument('--draws',type=int,default=16)
    a=ap.parse_args();torch.set_num_threads(2);start=time.time()
    if a.draws<2:raise ValueError('at least two device draws required')
    pilot_path=OUT/'buildability_pilot.json';pilot=json.loads(pilot_path.read_text())
    selected=next(r for r in pilot['rows'] if r['condition']['name']=='large_quadratic_noise_trained')
    base=OpticsConfig(**pilot['specification']['base']);cfg=replace(geometry(base,4,'quadratic'),oversample=4)
    training=NoiseConfig(**selected['training_noise']);n=pilot['specification']['n']
    checkpoint=ROOT/'runs/_buildability'/pilot['experiment_key']/'large_quadratic_noise_trained_s0/refine/ckpt.pt'
    source_files=[Path(__file__),ROOT/'owc/tolerances.py',ROOT/'owc/noise.py',ROOT/'owc/system.py',
                  ROOT/'owc/propagate.py',ROOT/'owc/levers.py',ROOT/'owc/config.py',pilot_path,checkpoint]
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    source_files += [wp,tp,vp]
    spec=dict(n=n,condition=selected['condition'],draws=a.draws,multipliers=[0.,.25,.5,1.,2.,4.,8.],
              fine_multipliers=[0.,.5,1.,2.],screen_vectors=['validation',0,1024],
              confirmation_vectors=['validation',1024,2048],calibration_vectors=['train',2304,2560],
              screen_device_seed_start=30000,confirmation_device_seed_start=40000,
              nominal_edge_um=training.edge_rounding*cfg.pitch*1e6,
              source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source_files})
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    run=ROOT/'runs/_tolerances'/key;run.mkdir(parents=True,exist_ok=True)
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'][:n,:n].float()
    train=torch.load(tp,map_location='cpu',weights_only=False)['X'][:,:n].double().numpy()
    val=torch.load(vp,map_location='cpu',weights_only=False)['X'][:,:n].double().numpy()
    cal=train[2304:2560];wc=W.double().numpy();tc=cal@wc.T
    w4=quantize_rtn(W,4,group_size=128).double().numpy()
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)['system']
    result=dict(evidence='frozen_design_factor_sweep_and_reserved_input_confirmation',experiment_key=key,
                specification=spec,rows=[],brackets=[],
                caveats=['A 32x32 sub-block, one trained design; not full-matrix robustness.',
                         'Sixteen device draws describe the sampled population, not production yield.',
                         'Nominal edges are fixed while other sources vary; edge-profile sweep changes the process mean.',
                         'Calibration uses train vectors; no gain is fitted on screen or confirmation inputs.',
                         'Factory calibration per static device and post-calibration drift are separate policies.',
                         'Wavelength assay follows the solver carrier/reference convention; interferometer path drift is not included.',
                         'Scalar thin-plate optics; no encoder/ADC/photon or thickness effects.'])
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
        (OUT/'construction_tolerances.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    def cmatrix(system,draw):
        with torch.no_grad():return system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy().astype(np.complex128)
    for os,split,device_start in [(4,'screen',30000),(8,'confirmation',40000)]:
        system=OpticalSystem(replace(cfg,oversample=os),N=n,M=n,device=a.device)
        system.load_state_dict(state,strict=True);system.set_quant_beta(1.)
        ev=val[:1024] if split=='screen' else val[1024:2048];target=ev@wc.T
        e4=relative_error(ev@w4.T,target)
        nominal=combined_profile(training,0)
        c0=cmatrix(system,sample_draw(nominal,system,make_generator(device_start)))
        gain0=fit_gain((cal@c0.T).real,tc)
        multipliers=spec['multipliers'] if split=='screen' else spec['fine_multipliers']
        for factor in (*FACTORS,'combined'):
            for multiplier in multipliers:
                dest=run/f'{split}_{factor}_{multiplier:g}.json'
                if dest.exists():
                    row=json.loads(dest.read_text());result['rows'].append(row);continue
                profile=combined_profile(training,multiplier) if factor=='combined' else isolated_profile(training,factor,multiplier)
                errors=[];frozen=[];gains=[];eta=[]
                # Deterministic nominal / edge-only profiles require one evaluation.
                deterministic=factor=='edge_rounding' or multiplier==0
                count=1 if deterministic else a.draws
                for d in range(count):
                    c=cmatrix(system,sample_draw(profile,system,make_generator(device_start+d)))
                    gain=fit_gain((cal@c.T).real,tc);y=(ev@c.T).real
                    errors.append(relative_error(gain*y,target));frozen.append(relative_error(gain0*y,target));gains.append(gain)
                    eta.append(float(np.sum(np.abs(ev@c.T)**2)/np.sum(ev**2)))
                label,unit,physical=MAGNITUDES[factor] if factor!='combined' else ('Combined random errors','×',lambda c,n:multiplier)
                row=dict(split=split,oversample=os,factor=factor,label=label,multiplier=multiplier,
                         magnitude=physical(cfg,profile),unit=unit,physical_profile=physical_profile(cfg,profile),
                         deterministic=deterministic,int4_error=e4,**summarize_draws(errors,e4),
                         frozen_gain_median_ratio=float(np.median(frozen)/e4),frozen_gain_p95_ratio=float(np.quantile(frozen,.95)/e4),
                         gain_median=float(np.median(gains)),eta_median=float(np.median(eta)),
                         device_ratios=[float(e/e4) for e in errors])
                dest.write_text(json.dumps(row,indent=2));result['rows'].append(row);save()
                print(split,factor,multiplier,'median_R',round(row['median_ratio'],4),'p95',round(row['p95_ratio'],4),flush=True)
        del system
        if torch.cuda.is_available():torch.cuda.empty_cache()
        save()
    for factor in FACTORS:
        rows=[r for r in result['rows'] if r['split']=='screen' and r['factor']==factor]
        # Edge smoothing is an interval around a process mean, not monotone from sharp zero.
        if factor=='edge_rounding':
            result['brackets'].append(dict(factor=factor,unit=rows[0]['unit'],kind='sampled_process_window',
                                          tested_passing_values=[r['magnitude'] for r in rows if r['p95_ratio']<=1]))
        else:
            result['brackets'].append(dict(factor=factor,unit=rows[0]['unit'],kind='sampled_p95_bracket',
                                          **sampled_pass_bracket([(r['magnitude'],r['p95_ratio']) for r in rows])))
    save();print('FINISHED',key,'seconds',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
