"""Selected R1 operating points at finer wave resolution, without new photons.

Original grid-8 results remain immutable. Both grids are scored with the same
grid-12 training scalar/ADC calibration and the ORIGINAL common carrier alpha.
An additional grid-12 replay freezes the original grid-8 calibration too.
This is a selected-control numerical audit, not an extra assembly-yield sample.
"""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from owc.baselines import quantize_rtn
from owc.source_routing import make_calibration,assess,steady_modes
from study_source_routing import cases_from_protocol

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';DATA=OUT/'source_routing_r1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2);wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    wt=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();W=wt.double().numpy();W4=quantize_rtn(wt,4,group_size=128).double().numpy()
    cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352,:256].double().numpy()
    x=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048,:256].float().double().numpy()
    rng=np.random.default_rng(114000);encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    protocol=ROOT/'configs/source_routing_r1.json';p=json.loads(protocol.read_text());cases,index=cases_from_protocol(p)
    selected=[('baseline',cases[index['baseline']]),('field6',{'source':{'quantization':'field','bits':6}})]
    selected += [('loss3',{'loss_db':3}),('loss6',{'loss_db':6}),('phase_minus0.1',{'phase_rad':-.1}),('phase_plus0.1',{'phase_rad':.1})]
    for profile in p['joint_profiles']:
        spec={k:v for k,v in profile.items() if k!='id'};selected.append((profile['id']+'_steady',spec))
        for start in [4,6]:selected.append((profile['id']+f'_both_start{start}',dict(spec,transition='both',start_tau_encoder=start,router_tau_over_encoder=1)))
    sources={str(path.relative_to(ROOT)):sha(path) for path in [Path(__file__),protocol,ROOT/'owc/source_routing.py',ROOT/'scripts/study_source_routing.py',wp,tp,vp]}
    records=[]
    for assembly in [0,5]:
        paths=[OUT/f'module_m1/s4_a{assembly}_os{os}_p2_g1_nominal.json' for os in [8,12]]
        matrices=[]
        for path in paths:
            meta=json.loads(path.read_text());cp=ROOT/'runs/_shared_module'/meta['experiment_key']/'C.npy'
            matrices.append(np.load(cp).astype(complex));sources[str(path.relative_to(ROOT))]=sha(path);sources[str(cp.relative_to(ROOT))]=sha(cp)
        factory_path=DATA/f'assembly{assembly}_factory.json';factory=json.loads(factory_path.read_text());sources[str(factory_path.relative_to(ROOT))]=sha(factory_path)
        original=factory['fixed'];fine=make_calibration(matrices[1],4,W,cal,encoder,carrier_alpha=original['alpha'],scale_reference=factory['scale_reference'])
        assert fine['alpha']==original['alpha']
        for name,spec in selected:
            low=assess(matrices[0],4,W,W4,x,encoder,fine,spec,assembly)
            high=assess(matrices[1],4,W,W4,x,encoder,fine,spec,assembly)
            frozen=assess(matrices[1],4,W,W4,x,encoder,original,spec,assembly)
            records.append(dict(assembly=assembly,condition=name,specification=spec,
                low_core_R=low['metrics']['core']['median_R'],high_core_R=high['metrics']['core']['median_R'],
                low_full_R=low['metrics']['full']['median_R'],high_full_R=high['metrics']['full']['median_R'],
                high_with_original_core_R=frozen['metrics']['core']['median_R'],high_with_original_full_R=frozen['metrics']['full']['median_R'],
                low_pass=low['passes'],high_pass=high['passes'],high_with_original_pass=frozen['passes']))
        print('R1 resolution assembly',assembly,'complete',flush=True)
    for name,digest in sources.items():assert sha(ROOT/name)==digest
    result=dict(scope=f'Selected assembly 0 and weakest grid-8 core assembly 5, {len(selected)} controls each, grid 8 versus 12',
                selection='Exploratory worst-case check selected after the original R1 sweep; no candidate or holdout retuning',
                carrier_policy='Original per-assembly alpha, unchanged in all comparisons',
                calibration_policy='Primary grid pair shares finer training gain/ADC calibration; original-calibration fine replay also recorded',
                rows=records,maximum_core_R_change=max(abs(r['high_core_R']-r['low_core_R']) for r in records),
                maximum_full_R_change=max(abs(r['high_full_R']-r['low_full_R']) for r in records),
                primary_classification_changes=sum(r['low_pass']!=r['high_pass'] for r in records),source_sha256=sources,
                created_utc=datetime.now(timezone.utc).isoformat(),hardware_measurements=0)
    (OUT/'source_routing_r1_resolution.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','source_sha256']}),flush=True)


if __name__=='__main__':main()
