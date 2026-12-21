"""Collect M1 paired assemblies, convergence and frozen-calibration controls."""
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from owc.baselines import quantize_rtn
from owc.candidate import BlockSettings
from owc.module_assay import patch_scores,clean_prediction

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';DATA=OUT/'module_m1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_case(side,assembly,os,pad=2,condition='nominal'):
    path=DATA/f's{side}_a{assembly}_os{os}_p{pad}_g1_{condition}.json'
    if not path.exists():return None
    data=json.loads(path.read_text());data['_file']=path;data['_run']=ROOT/'runs/_shared_module'/data['experiment_key']
    return data


def core_matrix(C,side):
    ports=[0,1,side,side+1];indices=np.concatenate([np.arange(i*64,(i+1)*64) for i in ports])
    return C[np.ix_(indices,indices)],ports


def numerical_pair(low,high,W,W4,x,encoder):
    side=high['specification']['side'];A=np.load(low['_run']/'C.npy');B=np.load(high['_run']/'C.npy')
    records=json.loads((ROOT/high['calibration_file']).read_text())['records'];D=side*64
    ya=clean_prediction(A,side,x,encoder,records);yb=clean_prediction(B,side,x,encoder,records)
    target=x[:,:D]@W[:D,:D].T;den=np.linalg.norm(target)*high['rows']['full']['int4_error']
    ac,ports=core_matrix(A,side);bc,_=core_matrix(B,side);fr=[records[i] for i in ports]
    ca=clean_prediction(ac,2,x[:,:128],encoder,fr);cb=clean_prediction(bc,2,x[:,:128],encoder,fr)
    core_target=x[:,:128]@W[:128,:128].T;core_den=np.linalg.norm(core_target)*high['rows']['matched_core']['int4_error']
    settings=BlockSettings(**json.loads((ROOT/high['calibration_file']).read_text())['settings'])
    scores=patch_scores(A,side,W,W4,x,encoder,records,settings,high['specification']['assembly'])
    return dict(side=side,assembly=high['specification']['assembly'],low_grid=low['specification']['optics']['oversample'],
                high_grid=high['specification']['optics']['oversample'],low_padding=low['specification']['optics']['pad_factor'],
                high_padding=high['specification']['optics']['pad_factor'],
                relative_complex_transfer_change=float(np.linalg.norm(A-B)/np.linalg.norm(B)),
                full_clean_change_over_int4_error=float(np.linalg.norm(ya-yb)/den),
                core_clean_change_over_int4_error=float(np.linalg.norm(ca-cb)/core_den),
                full_fixed_cal_R_change=abs(scores['full']['median_ratio']-high['rows']['full']['median_ratio']),
                core_fixed_cal_R_change=abs(scores['matched_core']['median_ratio']-high['rows']['matched_core']['median_ratio']))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');ap.add_argument('--validate',action='store_true');a=ap.parse_args()
    torch.set_num_threads(2);protocol=json.loads((ROOT/'configs/module_m1.json').read_text())
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    wt=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();W=wt.double().numpy();W4=quantize_rtn(wt,4,group_size=128).double().numpy()
    x=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048].double().numpy();rng=np.random.default_rng(114000)
    encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    result=dict(id='M1',complete=False,scope=protocol['scope'],nominal=[],sampled_screens=[],numerical=[],drift=[],reference=[],isolation=[],clear=[],hardware_measurements=0)
    cases=[]
    for side in [2,4]:
        for assembly in range(8):
            low=load_case(side,assembly,4);high=load_case(side,assembly,8)
            for item in [low,high]:
                if item and item.get('complete'):cases.append(item)
            if not high or not high.get('complete'):continue
            D=side*64;records=json.loads((ROOT/high['calibration_file']).read_text())['records'];energy=sum(64*1000*6.62607015e-34*299792458/high['wavelength_m']/f['eta_mode'] for f in records)
            row=dict(side=side,assembly=assembly,full_R=high['rows']['full']['median_ratio'],core_R=high['rows']['matched_core']['median_ratio'],
                     full_passes=high['rows']['full']['passes'],core_passes=high['rows']['matched_core']['passes'],
                     neighbor_power_fraction=high['neighbor_mode_power_fraction'],active_width_mm=(side*64+(side-1)*64)*15.04e-3,
                     signal_source_energy_floor_nJ=energy*1e9,source=str(high['_file'].relative_to(ROOT)))
            result['nominal'].append(row)
            if low and low.get('complete'):result['numerical'].append(numerical_pair(low,high,W,W4,x,encoder))
        rows=[r for r in result['nominal'] if r['side']==side]
        if rows:
            core=[r['core_R'] for r in rows];full=[r['full_R'] for r in rows]
            result['sampled_screens'].append(dict(side=side,assemblies=len(rows),all_sampled_pass=all(r['full_passes'] and r['core_passes'] for r in rows),
                 core_median=float(np.median(core)),core_p95=float(np.quantile(core,.95)),core_max=max(core),
                 full_median=float(np.median(full)),full_p95=float(np.quantile(full,.95)),full_max=max(full)))
        baseline=load_case(side,0,8)
        if baseline and baseline.get('complete'):
            for r in baseline['reference_controls']:
                result['reference'].append(dict(side=side,path_change_nm=r['reference_path_change_nm'],full_R=r['metrics']['full']['median_ratio'],core_R=r['metrics']['matched_core']['median_ratio']))
        drift=load_case(side,0,8,condition='drift')
        if drift and drift.get('complete'):
            cases.append(drift);result['drift'].append(dict(side=side,full_R=drift['rows']['full']['median_ratio'],core_R=drift['rows']['matched_core']['median_ratio'],
                recalibrated_full_R=drift['retuned_training_control']['full']['median_ratio'],recalibrated_core_R=drift['retuned_training_control']['matched_core']['median_ratio'],
                total_path_change_m=sum(drift['physical_gaps_m'])-sum(baseline['physical_gaps_m'])))
    base=load_case(4,0,8);fine=load_case(4,0,12);wide=load_case(4,0,4,pad=4)
    if fine and fine.get('complete'):
        cases.append(fine);result['numerical'].append(numerical_pair(base,fine,W,W4,x,encoder))
    if wide and wide.get('complete'):
        cases.append(wide);result['numerical'].append(numerical_pair(load_case(4,0,4),wide,W,W4,x,encoder))
    clear=load_case(4,0,8,condition='clear')
    if clear and clear.get('complete'):
        cases.append(clear);result['clear'].append(dict(side=4,full_R=clear['rows']['full']['median_ratio'],core_R=clear['rows']['matched_core']['median_ratio'],neighbor_power_fraction=clear['neighbor_mode_power_fraction']))
    isolated=load_case(4,0,8,condition='isolated')
    if isolated and base and base.get('complete'):
        cases.append(isolated);C=np.load(base['_run']/'C.npy')
        for i in isolated['selected_sources']:
            path=isolated['_run']/f'source{i}.npy';part=np.load(path);alone=part[i*64:(i+1)*64,:];joint=C[i*64:(i+1)*64,i*64:(i+1)*64]
            result['isolation'].append(dict(source_port=i,q_tile_id=(i//4)*9+i%4,diagonal_complex_change_fraction=float(np.linalg.norm(joint-alone)/np.linalg.norm(alone))))
    progress=json.loads((OUT/'module_m1_progress.json').read_text());result['campaign_stage']=progress['stage']
    result['complete']=progress['stage']=='complete' and len(result['nominal'])==16 and len(result['numerical'])==18 and len(result['drift'])==2 and bool(result['clear']) and len(result['isolation'])==6
    if not a.partial and not result['complete']:raise ValueError('campaign or required controls incomplete')
    all_sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'configs/module_m1.json',ROOT/'owc/module_assay.py',wp,vp]}
    for case in cases:all_sources[str(case['_file'].relative_to(ROOT))]=sha(case['_file'])
    result['source_sha256']=all_sources;result['created_utc']=datetime.now(timezone.utc).isoformat()
    if a.validate:
        assert result['complete'];sources={};artifacts={};replays=[]
        for case in cases:
            for name,digest in case['source_sha256'].items():
                if name in sources:assert sources[name]==digest,'source version changed within M1 '+name
                sources[name]=digest
            side=case['specification']['side'];assert side in [2,4]
            spec=case['specification'];assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]==case['experiment_key']
            selected=list(range(side*side)) if case['complete'] else case['selected_sources']
            for i in selected:
                path=case['_run']/f'source{i}.npy';part=np.load(path);assert part.shape==(side*side*64,64) and np.isfinite(part).all()
                artifacts[str(path.relative_to(ROOT))]=sha(path)
            if not case['complete']:continue
            C=np.load(case['_run']/'C.npy');assert C.shape==(side*side*64,side*side*64) and np.isfinite(C).all()
            assert np.array_equal(C,np.concatenate([np.load(case['_run']/f'source{i}.npy') for i in range(side*side)],axis=1))
            assert case['maximum_transfer_singular_value']<=1.0001
            records=json.loads((ROOT/case['calibration_file']).read_text())['records'];settings=BlockSettings(**protocol['receiver'])
            actual=patch_scores(C,side,W,W4,x,encoder,records,settings,spec['assembly'])
            for key,score in actual.items():
                assert np.allclose(score['dynamic_repeat_ratios'],case['rows'][key]['dynamic_repeat_ratios'],atol=1e-12,rtol=0)
                assert score['passes']==case['rows'][key]['passes']
            replays.append(dict(case=case['_file'].name,maximum_ratio_difference=max(abs(actual[k]['median_ratio']-case['rows'][k]['median_ratio']) for k in actual)))
        for name,digest in sources.items():assert sha(ROOT/name)==digest,'changed source '+name
        result['validation']=dict(source_files_verified=len(sources),field_source_parts_verified=len(artifacts),assessment_replays=len(replays),
                                  maximum_replay_difference=max(r['maximum_ratio_difference'] for r in replays),phase_artifact_sha256=artifacts)
        (OUT/'module_m1_validation.json').write_text(json.dumps(result['validation'],indent=2))
    (OUT/'module_m1_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','nominal','numerical','validation']}),flush=True)


if __name__=='__main__':main()
