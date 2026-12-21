"""R1 reproducible, resumable source/routing sensitivity on frozen M1 matrices."""
from dataclasses import asdict
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.baselines import quantize_rtn
from owc.source_routing import SourceState,make_calibration,assess

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';DATA=OUT/'source_routing_r1'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cases_from_protocol(p):
    cases={};axes={}
    def add(spec):
        spec=dict(spec);spec.pop('id',None)
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
        cases[key]=spec;return key
    baseline=add({})
    for axis,values in p['sweeps'].items():
        source=axis in asdict(SourceState())
        axes[axis]=[]
        for value in values:
            default=getattr(SourceState(),axis) if source else 0
            spec={} if value==default else ({'source':{axis:value}} if source else {axis:value})
            axes[axis].append(dict(value=value,case=add(spec)))
    coding=[]
    for quant,bits in p['coding_controls']:
        spec={} if (quant,bits)==('field',8) else {'source':{'quantization':quant,'bits':bits}}
        coding.append(dict(quantization=quant,bits=bits,case=add(spec)))
    scaled=add({'source':{'architecture':'scaled'}})
    settling=[]
    for ratio in p['router_tau_over_encoder']:
        for condition in p['settling_conditions']:
            for start in p['settling_starts_tau_encoder']:
                if condition=='hold':key=baseline
                else:key=add(dict(transition=condition,start_tau_encoder=start,router_tau_over_encoder=ratio))
                settling.append(dict(condition=condition,router_tau_over_encoder=ratio,start_tau_encoder=start,case=key))
    joint=[]
    for profile in p['joint_profiles']:
        spec={k:v for k,v in profile.items() if k!='id'}
        joint.append(dict(id=profile['id'],transition='steady',case=add(spec)))
        for start in [2,4,6,8]:
            joint.append(dict(id=profile['id'],transition='both',start_tau_encoder=start,
                              case=add(dict(spec,transition='both',start_tau_encoder=start,router_tau_over_encoder=1))))
    return cases,dict(baseline=baseline,axes=axes,coding=coding,scaled_control=scaled,settling=settling,joint=joint)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--assemblies',default='0,1,2,3,4,5,6,7');ap.add_argument('--limit',type=int)
    ap.add_argument('--validate',action='store_true');a=ap.parse_args();torch.set_num_threads(2);DATA.mkdir(parents=True,exist_ok=True)
    protocol_path=ROOT/'configs/source_routing_r1.json';p=json.loads(protocol_path.read_text());cases,index=cases_from_protocol(p)
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    Wt=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();W4=quantize_rtn(Wt,4,group_size=128).double().numpy();W=Wt.double().numpy()
    cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352,:256].double().numpy()
    x=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048,:256].float().double().numpy()
    s=np.concatenate([np.max(np.abs(cal[:,c*64:(c+1)*64]),axis=1) for c in range(4)]);scale_reference=float(np.sqrt(np.mean(s*s)))
    rng=np.random.default_rng(114000);encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    assemblies=[int(i) for i in a.assemblies.split(',')];selected=list(cases.items())[:a.limit] if a.limit else list(cases.items())
    progress=dict(stage='running',cases_per_assembly=len(cases),assemblies=assemblies,completed=0,total=len(selected)*len(assemblies))
    all_sources={str(path.relative_to(ROOT)):sha(path) for path in [Path(__file__),ROOT/'owc/source_routing.py',protocol_path,
                 ROOT/'owc/baselines.py',ROOT/'owc/levers.py',wp,tp,vp]}
    replay=[];start=time.time()
    for assembly in assemblies:
        module_path=OUT/f'module_m1/s4_a{assembly}_os8_p2_g1_nominal.json';module=json.loads(module_path.read_text())
        cp=ROOT/'runs/_shared_module'/module['experiment_key']/'C.npy';C=np.load(cp).astype(np.complex128)
        sources=dict(all_sources);sources[str(module_path.relative_to(ROOT))]=sha(module_path);sources[str(cp.relative_to(ROOT))]=sha(cp)
        settings=dict(photons=p['pooled_factory_detected_photons'],clip_rms=p['adc_range_rms'],scale_reference=scale_reference)
        factory=make_calibration(C,4,W,cal,encoder,**settings)
        control=make_calibration(C,4,W,cal,encoder,state=SourceState(architecture='scaled'),carrier_alpha=factory['alpha'],**settings)
        meta=dict(assembly=assembly,source_sha256=sources,fixed=factory,scaled=control,scale_reference=scale_reference,
                  training_scale_peak_over_rms=float(s.max()/scale_reference),training_scale_p99_over_rms=float(np.quantile(s,.99)/scale_reference),
                  source_energy_joule_per_read_floor=factory['carrier_photons_per_exposure']*6.62607015e-34*299792458/module['wavelength_m'])
        metapath=DATA/f'assembly{assembly}_factory.json'
        if metapath.exists():assert json.loads(metapath.read_text())==meta,'factory/source versions changed; use a distinct campaign'
        else:metapath.write_text(json.dumps(meta,indent=2))
        for key,spec in selected:
            path=DATA/f'a{assembly}_{key}.json';calibration=control if spec.get('source',{}).get('architecture')=='scaled' else factory
            if path.exists():
                old=json.loads(path.read_text());assert old['source_sha256']==sources and old['specification']==spec,'cached result is stale'
                if a.validate:
                    actual=assess(C,4,W,W4,x,encoder,calibration,spec,assembly,p['dynamic_repeats'])
                    assert actual==old['result'],'assessment replay changed'
                    replay.append(dict(assembly=assembly,case=key,maximum_difference=0))
            else:
                result=assess(C,4,W,W4,x,encoder,calibration,spec,assembly,p['dynamic_repeats'])
                path.write_text(json.dumps(dict(assembly=assembly,case=key,specification=spec,result=result,source_sha256=sources,
                                               created_utc=datetime.now(timezone.utc).isoformat()),indent=2,allow_nan=False))
            progress.update(completed=progress['completed']+1,assembly=assembly,case=key,seconds=time.time()-start,updated_utc=datetime.now(timezone.utc).isoformat())
            (OUT/'source_routing_r1_progress.json').write_text(json.dumps(progress,indent=2))
            if progress['completed']%10==0 or key==index['baseline']:
                result=json.loads(path.read_text())['result'];print('R1',progress['completed'],'/',progress['total'],'assembly',assembly,
                    'case',key,'Rcore',round(result['metrics']['core']['median_R'],5),'seconds',round(time.time()-start,1),flush=True)
    progress.update(stage='complete' if not a.limit and assemblies==p['assemblies'] else 'partial',seconds=time.time()-start)
    (OUT/'source_routing_r1_progress.json').write_text(json.dumps(progress,indent=2))
    (DATA/'case_index.json').write_text(json.dumps(dict(cases=cases,index=index,source_sha256=all_sources),indent=2))
    if a.validate:(OUT/'source_routing_r1_replays.json').write_text(json.dumps(dict(replays=replay,assessments=len(replay),maximum_difference=0),indent=2))
    print('R1 END',json.dumps(progress),flush=True)


if __name__=='__main__':main()
