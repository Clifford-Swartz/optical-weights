"""R1J joint controls reusing frozen R1 physics and calibration."""
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.baselines import quantize_rtn
from owc.source_routing import assess

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';DATA=OUT/'source_routing_r1';EXTRA=DATA/'joint'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--validate',action='store_true');a=ap.parse_args();torch.set_num_threads(2);EXTRA.mkdir(exist_ok=True)
    protocol=ROOT/'configs/source_routing_r1_joint.json';p=json.loads(protocol.read_text());cases=[]
    for loss in p['loss_db']:
        for phase in p['phase_rad']:
            cases.append(dict(kind='grid',specification=dict(loss_db=loss,phase_rad=phase,additional_jitter_rad=p['additional_jitter_rad'],
                         leakage_power=p['leakage_power'],source=p['source'])))
    for condition in p['long_wait_conditions']:
        for start in p['long_wait_starts']:
            cases.append(dict(kind='long_wait',specification=dict(transition=condition,start_tau_encoder=start,router_tau_over_encoder=p['slow_router_tau_over_encoder'])))
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    wt=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();W=wt.double().numpy();W4=quantize_rtn(wt,4,group_size=128).double().numpy()
    x=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048,:256].float().double().numpy()
    rng=np.random.default_rng(114000);encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    rows=[];all_sources={};files={};replays=0;begin=time.time()
    for assembly in range(8):
        factory_path=DATA/f'assembly{assembly}_factory.json';factory=json.loads(factory_path.read_text())
        module_path=OUT/f'module_m1/s4_a{assembly}_os8_p2_g1_nominal.json';module=json.loads(module_path.read_text())
        C=np.load(ROOT/'runs/_shared_module'/module['experiment_key']/'C.npy').astype(complex)
        sources=dict(factory['source_sha256']);sources.update({str(path.relative_to(ROOT)):sha(path) for path in [Path(__file__),protocol,factory_path]})
        for name,digest in sources.items():
            if name in all_sources:assert all_sources[name]==digest
            all_sources[name]=digest
        for item in cases:
            key=hashlib.sha256(json.dumps(item['specification'],sort_keys=True).encode()).hexdigest()[:12]
            path=EXTRA/f'a{assembly}_{key}.json'
            if path.exists():
                data=json.loads(path.read_text());assert data['source_sha256']==sources and data['specification']==item['specification']
                if a.validate:
                    actual=assess(C,4,W,W4,x,encoder,factory['fixed'],item['specification'],assembly)
                    assert actual==data['result'];replays+=1
            else:
                result=assess(C,4,W,W4,x,encoder,factory['fixed'],item['specification'],assembly)
                data=dict(assembly=assembly,case=key,specification=item['specification'],result=result,source_sha256=sources)
                path.write_text(json.dumps(data,indent=2,allow_nan=False))
            rows.append(dict(kind=item['kind'],**data));files[str(path.relative_to(ROOT))]=sha(path)
        print('R1J assembly',assembly,'complete; seconds',round(time.time()-begin,1),flush=True)
    summary=[]
    for item in cases:
        selected=[r for r in rows if r['specification']==item['specification']]
        core=[r['result']['metrics']['core']['median_R'] for r in selected];full=[r['result']['metrics']['full']['median_R'] for r in selected]
        summary.append(dict(kind=item['kind'],specification=item['specification'],assemblies=len(selected),
            all_sampled_pass=all(r['result']['passes'] for r in selected),core_max=max(core),core_median=float(np.median(core)),
            full_max=max(full),full_median=float(np.median(full)),
            mean_detected_photons=float(np.mean([v for r in selected for v in r['result']['detected_signal_photons_per_mode']]))))
    for name,digest in all_sources.items():assert sha(ROOT/name)==digest,'changed R1J source '+name
    result=dict(id='R1J',complete=True,assessments=len(rows),case_count=len(cases),cases=summary,
                validation=dict(source_files_verified=len(all_sources),assessment_files_verified=len(files),assessment_replays=replays,maximum_replay_difference=0 if replays else None),
                source_sha256=dict(all_sources,**files),created_utc=datetime.now(timezone.utc).isoformat())
    (OUT/'source_routing_r1_joint_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('R1J COMPLETE',json.dumps({k:result[k] for k in ['assessments','case_count','validation']}),flush=True)


if __name__=='__main__':main()
