"""Collect R1 accuracy envelopes without interpolating untested boundaries."""
from dataclasses import asdict
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from study_source_routing import cases_from_protocol
from owc.source_routing import SourceState,encoded_field,route_vector,integrated_transition

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers';DATA=OUT/'source_routing_r1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def summarize(key,spec,rows):
    core=[r['result']['metrics']['core']['median_R'] for r in rows];full=[r['result']['metrics']['full']['median_R'] for r in rows]
    photons=[p for r in rows for p in r['result']['detected_signal_photons_per_mode']]
    return dict(case=key,specification=spec,assemblies=len(rows),all_sampled_pass=all(r['result']['passes'] for r in rows),
        core_median=float(np.median(core)),core_p95=float(np.quantile(core,.95)),core_max=max(core),core_min=min(core),
        full_median=float(np.median(full)),full_max=max(full),worst_core_assembly=rows[int(np.argmax(core))]['assembly'],
        mean_detected_photons=float(np.mean(photons)),minimum_route_detected_photons=min(photons),maximum_route_detected_photons=max(photons),
        largest_clipped_fraction=max(r['result']['mean_clipped_fraction'] for r in rows))


def brackets(rows,origin):
    result={}
    base=next((r for r in rows if r['value']==origin),None)
    for direction in [-1,1]:
        ordered=sorted([r for r in rows if (r['value']-origin)*direction>0],key=lambda r:abs(r['value']-origin))
        last=origin if base and base['all_sampled_pass'] else None;first=None;nonmonotonic=False
        for row in ordered:
            if not row['all_sampled_pass'] and first is None:first=row['value']
            elif row['all_sampled_pass']:
                if first is None:last=row['value']
                else:nonmonotonic=True
        result['negative' if direction<0 else 'positive']=dict(last_contiguous_tested_pass=last,first_tested_failure=first,later_tested_recovery=nonmonotonic)
    return result


def independent_transition_audit():
    """Gauss quadrature through the complete input bank, bypassing route_matrix."""
    module=json.loads((OUT/'module_m1/s4_a0_os8_p2_g1_nominal.json').read_text());C=np.load(ROOT/'runs/_shared_module'/module['experiment_key']/'C.npy').astype(complex)
    X=torch.load(ROOT/'data/acts/smollm2/L15_attn_in_eval.pt',map_location='cpu',weights_only=False)['X'][1024:1028,:256].double().numpy()
    rng=np.random.default_rng(114000);encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    source=SourceState(bias_rad=.005,chirp_rad=.05,amplitude_sigma=.005,channel_phase_sigma=.01)
    nodes,weights=np.polynomial.legendre.leggauss(24);maximum_field=0.;maximum_power=0.;maximum_incident=0.;probes=0
    for i in [0,5,15]:
        old=(i-1)%16;c=i%4;oc=old%4
        current,_=encoded_field(X[:,c*64:(c+1)*64],encoder,source)
        previous,_=encoded_field(np.roll(X[:,oc*64:(oc+1)*64],1,axis=0),encoder,source)
        new=route_vector(i,16,3,.01);prior=route_vector(old,16,3,.01)
        for start in [0.,4.]:
            exact,power,incident=integrated_transition(C,i,current,previous,new,prior,start,1.,1.,4.)
            numerical=np.zeros_like(exact);p=0.;inp=0.
            for node,weight in zip(nodes,weights):
                t=start+(node+1)/2;z=current+(previous-current)*np.exp(-t)
                r=new+(prior-new)*np.exp(-t/4)
                whole=np.concatenate([z*coefficient for coefficient in r],axis=1)
                out=whole@C[i*64:(i+1)*64,:].T
                numerical+=weight*out/2;p+=weight*float(np.mean(abs(out)**2))/2
                inp+=weight*float(np.mean(np.sum(abs(whole)**2,axis=1)))/2
            maximum_field=max(maximum_field,float(np.max(abs(exact-numerical))))
            maximum_power=max(maximum_power,abs(power-p));maximum_incident=max(maximum_incident,abs(incident-inp));probes+=1
    assert maximum_field<1e-12 and maximum_power<1e-12 and maximum_incident<1e-12
    return dict(full_input_bank_quadrature_probes=probes,quadrature_nodes=24,maximum_complex_field_difference=maximum_field,
                maximum_output_power_difference=maximum_power,maximum_incident_power_difference=maximum_incident)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');ap.add_argument('--validate',action='store_true');a=ap.parse_args()
    torch.set_num_threads(2);p=json.loads((ROOT/'configs/source_routing_r1.json').read_text());cases,index=cases_from_protocol(p)
    allrows={};sources={};result_paths={}
    for key,spec in cases.items():
        rows=[]
        for assembly in p['assemblies']:
            path=DATA/f'a{assembly}_{key}.json'
            if not path.exists():continue
            row=json.loads(path.read_text());assert row['specification']==spec and row['assembly']==assembly and row['case']==key
            assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]==key
            rows.append(row);result_paths[str(path.relative_to(ROOT))]=sha(path)
            for name,digest in row['source_sha256'].items():
                if name in sources:assert sources[name]==digest,'R1 source versions disagree: '+name
                sources[name]=digest
        if rows:allrows[key]=summarize(key,spec,rows)
    progress=json.loads((OUT/'source_routing_r1_progress.json').read_text())
    complete=progress['stage']=='complete' and len(allrows)==len(cases) and all(r['assemblies']==8 for r in allrows.values())
    if not a.partial:assert complete,'R1 campaign incomplete'
    result=dict(id='R1',complete=complete,case_count=len(cases),assessment_count=len(result_paths),hardware_measurements=0,
                baseline=allrows.get(index['baseline']),cases=list(allrows.values()),axes={},brackets={},coding=[],settling=[],settling_summary=[],joint=[],factory=[])
    for axis,entries in index['axes'].items():
        rows=[dict(value=e['value'],**allrows[e['case']]) for e in entries if e['case'] in allrows]
        result['axes'][axis]=rows;origin=getattr(SourceState(),axis) if axis in asdict(SourceState()) else 0
        result['brackets'][axis]=brackets(rows,origin)
    for r in index['coding']:
        if r['case'] in allrows:result['coding'].append(dict(quantization=r['quantization'],bits=r['bits'],**allrows[r['case']]))
    result['scaled_control']=allrows.get(index['scaled_control'])
    for r in index['settling']:
        if r['case'] in allrows:result['settling'].append(dict(condition=r['condition'],router_tau_over_encoder=r['router_tau_over_encoder'],
                    start_tau_encoder=r['start_tau_encoder'],completion_tau_encoder=r['start_tau_encoder']+1,**allrows[r['case']]))
    for ratio in p['router_tau_over_encoder']:
        for condition in p['settling_conditions']:
            rows=[r for r in result['settling'] if r['condition']==condition and r['router_tau_over_encoder']==ratio]
            starts=[r['start_tau_encoder'] for j,r in enumerate(rows) if all(v['all_sampled_pass'] and v['assemblies']==8 for v in rows[j:])]
            first=min(starts) if starts else None
            result['settling_summary'].append(dict(condition=condition,router_tau_over_encoder=ratio,
                earliest_tested_passing_start=first,earliest_tested_passing_completion=None if first is None else first+1,
                last_tested_start=max((r['start_tau_encoder'] for r in rows),default=None)))
    for r in index['joint']:
        if r['case'] in allrows:result['joint'].append(dict(profile=r['id'],transition=r['transition'],start_tau_encoder=r.get('start_tau_encoder'),**allrows[r['case']]))
    for assembly in p['assemblies']:
        path=DATA/f'assembly{assembly}_factory.json'
        if not path.exists():continue
        data=json.loads(path.read_text());fixed=data['fixed'];scaled=data['scaled']
        assert fixed['alpha']==scaled['alpha'],'scaled-source control gained free carrier power'
        assert np.isclose(fixed['photons_pooled_mean'],1000,rtol=1e-12)
        result['factory'].append(dict(assembly=assembly,carrier_alpha=fixed['alpha'],detected_photons_min=min(fixed['route_detected_photons']),
            detected_photons_max=max(fixed['route_detected_photons']),source_energy_joule_per_read_floor=data['source_energy_joule_per_read_floor'],
            scaled_training_carrier_peak_power_over_mean=data['training_scale_peak_over_rms']**2,
            scaled_training_carrier_p99_power_over_mean=data['training_scale_p99_over_rms']**2))
        result_paths[str(path.relative_to(ROOT))]=sha(path)
    joint_path=OUT/'source_routing_r1_joint_summary.json'
    if joint_path.exists():
        extra=json.loads(joint_path.read_text());assert extra['complete']
        result['joint_grid']=extra['cases'];result['joint_validation']=extra['validation']
        result['total_assessments_including_joint']=result['assessment_count']+extra['assessments']
        result_paths[str(joint_path.relative_to(ROOT))]=sha(joint_path)
    resolution_path=OUT/'source_routing_r1_resolution.json'
    if resolution_path.exists():
        resolution=json.loads(resolution_path.read_text())
        result['resolution_summary']={k:resolution[k] for k in ['scope','maximum_core_R_change','maximum_full_R_change','primary_classification_changes']}
        result_paths[str(resolution_path.relative_to(ROOT))]=sha(resolution_path)
    if a.validate:
        assert complete
        for name,digest in sources.items():assert sha(ROOT/name)==digest,'changed R1 input: '+name
        largest_detected_over_incident=0.;largest_incident_over_carrier=0.
        factories={i:json.loads((DATA/f'assembly{i}_factory.json').read_text())['fixed'] for i in range(8)}
        for key,spec in cases.items():
            for assembly in range(8):
                row=json.loads((DATA/f'a{assembly}_{key}.json').read_text())['result']
                incident=np.asarray(row['incident_signal_photons_per_read']);detected=np.asarray(row['detected_signal_photons_per_mode'])*64
                assert np.isfinite(incident).all() and np.isfinite(detected).all() and np.all(incident>=0) and np.all(detected>=0)
                ratio=detected/np.maximum(1e-30,incident);assert np.max(ratio)<=1+1e-8
                largest_detected_over_incident=max(largest_detected_over_incident,float(np.max(ratio)))
                if spec.get('source',{}).get('architecture','fixed')=='fixed':
                    available=factories[assembly]['carrier_photons_per_exposure']*spec.get('width_tau_encoder',1.)*10**(-spec.get('loss_db',0.)/10)
                    assert np.max(incident)<=available*(1+1e-8)
                    largest_incident_over_carrier=max(largest_incident_over_carrier,float(np.max(incident)/available))
        # Frozen-launch loss sweeps must reduce optical photons by exactly T.
        baseline=result['baseline'];maximum_loss_scaling_error=0.
        for r in result['axes']['loss_db']:
            expected=baseline['mean_detected_photons']*10**(-r['value']/10)
            maximum_loss_scaling_error=max(maximum_loss_scaling_error,abs(r['mean_detected_photons']/expected-1))
        assert maximum_loss_scaling_error<1e-12
        checks=dict(source_files_verified=len(sources),assessment_files_verified=len(cases)*8,
            maximum_loss_photon_scaling_relative_error=maximum_loss_scaling_error,
            largest_selected_detector_energy_fraction=largest_detected_over_incident,largest_fixed_source_used_carrier_fraction=largest_incident_over_carrier,
            **independent_transition_audit())
        replay_path=OUT/'source_routing_r1_replays.json'
        assert replay_path.exists(),'complete R1 replay campaign required'
        if replay_path.exists():
            replay=json.loads(replay_path.read_text());assert replay['assessments']==len(cases)*8 and replay['maximum_difference']==0
            checks['assessment_replays']=replay['assessments'];checks['maximum_replay_difference']=replay['maximum_difference']
            result_paths[str(replay_path.relative_to(ROOT))]=sha(replay_path)
        assert joint_path.exists(),'joint surface and long-wait controls required'
        assert extra['validation']['assessment_replays']==extra['assessments'] and extra['validation']['maximum_replay_difference']==0
        for name,digest in extra['source_sha256'].items():assert sha(ROOT/name)==digest,'changed R1J artifact '+name
        checks['joint_assessment_replays']=extra['assessments']
        assert resolution_path.exists(),'selected finer-grid controls required'
        for name,digest in resolution['source_sha256'].items():assert sha(ROOT/name)==digest,'changed R1 numerical control '+name
        checks['numerical_control_pairs']=len(resolution['rows']);checks['numerical_classification_changes']=resolution['primary_classification_changes']
        result['validation']=checks
        (OUT/'source_routing_r1_validation.json').write_text(json.dumps(checks,indent=2))
    result['source_sha256']=dict(sources,**result_paths)
    result['collector_sha256']=sha(__file__);result['created_utc']=datetime.now(timezone.utc).isoformat()
    (OUT/'source_routing_r1_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:result[k] for k in ['id','complete','case_count','assessment_count','total_assessments_including_joint','baseline','validation'] if k in result}),flush=True)


if __name__=='__main__':main()
