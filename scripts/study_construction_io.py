"""Combine frozen confirmed plate transfers with input and readout impairments.

No new wave optimization. Operating gains and ADC ranges are selected only on
training calibration vectors. Noise parameters are hypotheses. Source energy is
an ideal signal-only lower bound, excluding LO, encoding/routing and wall loss.
"""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time
import math
import numpy as np
import torch
from owc.baselines import quantize_rtn
from owc.levers import fit_gain,relative_error,summarize_draws,signed_encode,quantize_midrise,homodyne_draw

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2);start=time.time();path=OUT/'construction_confirm_64.json'
    confirmed=json.loads(path.read_text());spec=confirmed['specification'];n=spec['n']
    if len(confirmed['rows'])!=2*len(spec['seeds']):raise ValueError('confirmation must finish first')
    run=ROOT/'runs/_construction_confirm'/confirmed['experiment_key']
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'][:n,:n].float();w=W.double().numpy()
    cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:2560,:n].double().numpy()
    ev=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048,:n].double().numpy()
    tc=cal@w.T;target=ev@w.T;w4=quantize_rtn(W,4,group_size=128).double().numpy()
    e4=relative_error(ev@w4.T,target)
    settings=[dict(name='Optics only',bits=0,adc=0,photons=0,impaired=False),
              dict(name='8-bit input only',bits=8,adc=0,photons=0,impaired=False),
              dict(name='8-bit input + ADC8',bits=8,adc=8,photons=0,impaired=False)]
    for bits in [8,10]:
        for impaired in [False,True]:
            for photons in [30,100,300,1000,3000,10000,30000,100000]:
                settings.append(dict(name=f'{bits}-bit I/O'+(' + assumed noise' if impaired else ''),
                                     bits=bits,adc=bits,photons=photons,impaired=impaired))
    sources=[Path(__file__),ROOT/'owc/levers.py',ROOT/'owc/baselines.py',path,wp,tp,vp]
    cache_signature=dict(settings=settings,sources={str(p.relative_to(ROOT)):sha(p) for p in sources})
    cache_key=hashlib.sha256(json.dumps(cache_signature,sort_keys=True).encode()).hexdigest()[:12]
    cache_root=ROOT/'runs/_construction_io'/cache_key;cache_root.mkdir(parents=True,exist_ok=True)
    result=dict(evidence='frozen_64x64_construction_input_readout_budget',n=n,rows=[],
                settings=settings,int4_error=e4,calibration_vectors=['train',2304,2560],
                heldout_vectors=['validation',1024,2048],
                field_errors=dict(amplitude_sigma=.01,input_phase_sigma_rad=.02,reference_jitter_sigma_rad=.02,
                                  additional_read_noise_sqrt_photon=.25),
                caveats=['This is an operating-point study on previously used confirmation inputs, not a new held-out model gate.',
                         'A small matrix block, not a full decoder layer or language-model quality test.',
                         'Ideal sign and per-vector optical field normalization are assumed.',
                         'Strong-LO homodyne approximation; saturation, RIN, bandwidth and pulse statistics excluded.',
                         'Dynamic noise is sampled across vectors; device p95 is descriptive, not inference-latency p95.',
                         'Signal energy excludes LO, encoder/routing/wall loss and electronics.',
                         'Optical exposure cannot determine encoder, routing or readout settling time.'])
    designs=[(r,run,f"{'robust' if r['noise_aware'] else 'clean'}_s{r['seed']}",
              'Robust' if r['noise_aware'] else 'Clean') for r in confirmed['rows']]
    control_path=OUT/'construction_process_control_64.json'
    if control_path.exists():
        control=json.loads(control_path.read_text());sources.append(control_path)
        control_run=ROOT/'runs/_process_control'/control['experiment_key']
        designs.extend((r,control_run,f"process_s{r['seed']}",'Process only') for r in control['rows'])
    for row,location,name,policy in designs:
        for multiplier in [0.,.5,1.]:
            source=location/name/f'C_os8_errors{multiplier:g}.npz';sources.append(source)
            cache_file=cache_root/f'{name}_{multiplier:g}_{sha(source)[:12]}.json'
            if cache_file.exists():
                result['rows'].extend(json.loads(cache_file.read_text()));print('CACHED',name,multiplier,flush=True);continue
            first=len(result['rows'])
            matrices=np.load(source)['C'].astype(np.complex128)
            by_setting={i:dict(errors=[],etas=[],clipped=[],ranges=[]) for i in range(len(settings))}
            for d,c in enumerate(matrices):
                seed=70000+row['seed']*100+d
                rng=np.random.default_rng(seed)
                field_gain=(1+rng.normal(size=n)*.01)*np.exp(1j*rng.normal(size=n)*.02)
                cache={}
                for i,setting in enumerate(settings):
                    bits=setting['bits'];impaired=setting['impaired'];identity=(bits,impaired)
                    if identity not in cache:
                        qc=signed_encode(cal,bits) if bits else cal;qe=signed_encode(ev,bits) if bits else ev
                        cc=(qc*field_gain if impaired else qc)@c.T
                        ce=(qe*field_gain if impaired else qe)@c.T
                        actual_cal=qc*field_gain if impaired else qc
                        gain=fit_gain(cc.real,tc);eta=float(np.sum(np.abs(cc)**2)/np.sum(np.abs(actual_cal)**2))
                        cache[identity]=(cc,ce,gain,eta)
                    cc,ce,gain,eta=cache[identity]
                    y=ce.real if not setting['photons'] else homodyne_draw(ce,cc,setting['photons'],
                        phase_jitter=.02 if impaired else 0.,read_noise=.25 if impaired else 0.,seed=seed+10000)
                    clipped=0.;chosen=0.
                    if setting['adc']:
                        rms=math.sqrt(float(np.mean(cc.real**2)))
                        chosen=min([4.,8.,16.],key=lambda k:relative_error(gain*quantize_midrise(cc.real,k*rms,setting['adc']),tc))
                        limit=chosen*rms;clipped=float(np.mean(np.abs(y)>limit))
                        y=quantize_midrise(y,limit,setting['adc'])
                    bucket=by_setting[i];bucket['errors'].append(relative_error(gain*y,target));bucket['etas'].append(eta)
                    bucket['clipped'].append(clipped);bucket['ranges'].append(chosen)
            for i,setting in enumerate(settings):
                bucket=by_setting[i];summary=summarize_draws(bucket['errors'],e4)
                photons=setting['photons'];eta=float(np.median(bucket['etas']))
                joules=n*photons*6.62607015e-34*299792458/(940e-9)/eta if photons else None
                result['rows'].append(dict(seed=row['seed'],policy=policy,construction_multiplier=multiplier,
                                           **setting,**summary,eta_median=eta,
                                           clipping_fraction_median=float(np.median(bucket['clipped'])),
                                           calibration_adc_range_rms_median=float(np.median(bucket['ranges'])),
                                           signal_source_joule_per_calibration_vector_floor=joules))
            cache_file.write_text(json.dumps(result['rows'][first:],indent=2,allow_nan=False))
            print('SCORED',name,'construction',multiplier,'settings',len(settings),flush=True)
    result['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in sources}
    result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
    (OUT/'construction_io.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('FINISHED','rows',len(result['rows']),'seconds',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
