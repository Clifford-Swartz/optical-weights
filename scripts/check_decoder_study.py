"""Audit complete layer coverage, source closure and sampled wave recomputation."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.layer_tiles import NAMES,tile_manifest,layer_resources
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    names=['layer_inventory.json','layer_frontend_controls.json','layer_compiler_pilot.json','layer_pilot_diagnosis.json',
           'layer_receiver_controls.json','layer_attention_preview.json','layer_packing_pilot.json','layer_compiled.json','layer_audit_os4.json','layer_audit_os8.json','layer_receiver_variant.json']
    names += sorted(p.name for p in OUT.glob('layer_joint_*.json'))
    names.append('layer_down_stripe_preview.json')
    if (OUT/'layer_operating_envelope.json').exists():names.append('layer_operating_envelope.json')
    for optional in ['layer_package.json','layer_package_validation.json']:
        if (OUT/optional).exists():names.append(optional)
    data={n:json.loads((OUT/n).read_text()) for n in names};files=set()
    for item in data.values():
        sources=item.get('source_sha256',item.get('specification',{}).get('source_sha256',{}));assert sources
        for name,digest in sources.items():
            assert sha(ROOT/name)==digest,'changed source '+name
            files.add(name)
    inv=data['layer_inventory.json'];study=data['layer_compiled.json'];manifest=tile_manifest(inv['shapes'])
    assert layer_resources(inv['shapes'])==inv['resources']
    assert len(manifest)==864 and inv['resources']['weights']==3538944
    assert study['completed_tiles']==783 and study['reference_transfers_complete']
    spec=study['specification'];assert spec['training']==[0,2048] and spec['tuning']==[2048,2304] and spec['calibration']==[2304,4352]
    assert spec['tile_ids']==list(range(81,864)) and all(t['name']!='q_proj' for t in study['tiles'])
    assert hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]==study['experiment_key']
    run=ROOT/'runs/_decoder_tiles'/study['experiment_key'];q=json.loads((OUT/'projection_tiled_compiled.json').read_text())
    qrun=ROOT/'runs/_projection_tiles'/q['experiment_key'];qphases=np.load(qrun/'all_phases.npy')
    artifacts={};maxnorm=0.
    for t in manifest:
        i=t['id'];path=qrun/'all_phases.npy' if i<81 else run/f'phase_tile{i}.npy'
        phases=qphases[i] if i<81 else np.load(path)
        assert phases.shape==(4,64,64) and np.isfinite(phases).all()
        artifacts[str(path.relative_to(ROOT))]=sha(path)
        for os in [4,8]:
            p=qrun/f'C_os{os}_device0_tile{i}.npy' if i<81 else run/f'C_os{os}_tile{i}.npy';C=np.load(p)
            assert C.shape==(64,64) and np.iscomplexobj(C) and np.isfinite(C).all()
            norm=float(np.linalg.svd(C,compute_uv=False)[0]);maxnorm=max(maxnorm,norm)
            assert norm<=1.0001,'nonpassive transfer '+str(p)
            artifacts[str(p.relative_to(ROOT))]=sha(p)
    preview=data['layer_attention_preview.json'];assert not preview['complete_decoder_layer'] and preview['compiled_tiles']==216
    preview_max=0.;preview_dir=ROOT/'runs/_decoder_attention'/study['experiment_key']
    for i in range(81,216):
        a=np.load(preview_dir/f'C_os8_tile{i}.npy');b=np.load(run/f'C_os8_tile{i}.npy')
        preview_max=max(preview_max,float(np.max(np.abs(a-b))));assert np.allclose(a,b,rtol=1e-6,atol=1e-7)
    stripe=data['layer_down_stripe_preview.json'];assert not stripe['complete_projection'] and stripe['separate_optical_measurements']==24
    stripe_dir=ROOT/'runs/_decoder_down_stripe'/study['experiment_key'];stripe_max=0.
    for i in range(648,672):
        a=np.load(stripe_dir/f'C_os8_tile{i}.npy');b=np.load(run/f'C_os8_tile{i}.npy')
        stripe_max=max(stripe_max,float(np.max(np.abs(a-b))));assert np.allclose(a,b,rtol=1e-6,atol=1e-7)
    primary=data['layer_audit_os8.json'];fine=data['layer_audit_os4.json'];variant=data['layer_receiver_variant.json']
    protocol=json.loads((ROOT/'configs/decoder_layer_l1.json').read_text())
    assert primary['settings']==protocol['primary_receiver']
    assert variant['settings']=={k:v for k,v in protocol['receiver_option'].items() if k!='selection'}
    assert primary['digital_weight_complement'] is False and primary['post_sum_refitting'] is False
    assert primary['resources']==inv['resources'] and primary['oversample']==8 and fine['oversample']==4
    for audit in [primary,fine,variant]:
        assert {r['name'] for r in audit['matrix_rows']}==set(NAMES)
        for r in audit['matrix_rows']:
            assert len(r['dynamic_repeat_ratios'])==4 and np.isclose(np.median(r['dynamic_repeat_ratios']),r['median_ratio'])
            assert r['passes']==(r['median_ratio']<=1)
    assert len(primary['model_rows'])>=4 and len(variant['model_rows'])==3
    for r in primary['model_rows']+variant['model_rows']:
        assert r['predicted_tokens']==303831 and r['windows']==297
        if 'matches_layer_int4' in r:assert r['matches_layer_int4']==(r['ppl']<=primary['model_rows'][1]['ppl'])
    controls=data['layer_frontend_controls.json']['rows']
    assert abs(primary['model_rows'][0]['ppl']-controls[0]['ppl'])<1e-6
    assert abs(primary['model_rows'][1]['ppl']-controls[1]['ppl'])<1e-6
    for os in [4,8]:
        cal=json.loads((OUT/f'layer_calibration_os{os}.json').read_text())
        assert cal['encoder_seed']==114000 and len(cal['tiles'])==864
        assert sorted(x['tile_id'] for x in cal['tiles'])==list(range(864))
        assert all(x['vectors']==2048 and x['photon_alpha']>0 and 0<x['eta_mode']<=1.0001 for x in cal['tiles'])
    joint_names=[n for n in names if n.startswith('layer_joint_')]
    assert len(joint_names)==6
    for name in joint_names:
        item=data[name];assert {r['tile_id'] for r in item['rows']}=={0,1,9,10}
        assert item['maximum_transfer_singular_value']<=1.0001
        assert item['off_diagonal_mode_power_over_diagonal_mode_power']>=0
    j8=data['layer_joint_os8_gap64_pad2.json'];j16=data['layer_joint_os16_gap64_pad2.json']
    fine_difference=max(abs(a['joint_array_ratio']-b['joint_array_ratio']) for a,b in zip(j8['rows'],j16['rows']))
    envelope=data.get('layer_operating_envelope.json')
    if envelope:
        assert len(envelope['rows'])==9 and not envelope['mask_retraining'] and not envelope['post_sum_refitting']
        assert {(x['photons'],x['reference_jitter_rad']) for x in envelope['rows']}=={(10,.02),(30,.02),(100,.02),(300,.02),(1000,.02),(3000,.02),(1000,.05),(1000,.1),(1000,.2)}
        for x in envelope['rows']:
            assert x['predicted_tokens']==303831 and x['windows']==297 and set(x['matrix_ratios'])==set(NAMES)
            assert x['matches_layer_int4']==(x['ppl']<=envelope['int4_layer_ppl'])
            assert x['all_matrix_gates_pass']==(max(x['matrix_ratios'].values())<=1)
        nominal=next(x for x in envelope['rows'] if x['photons']==1000 and x['reference_jitter_rad']==.02)
        assert nominal['ppl']==variant['model_rows'][0]['ppl']
        assert nominal['matrix_ratios']=={x['name']:x['dynamic_repeat_ratios'][0] for x in variant['matrix_rows']}
    # Independent regeneration, including full-layer global process/laser coupling.
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());noise=NoiseConfig(**c1['nominal_construction_noise'])
    system=OpticalSystem(OpticsConfig(**c1['optics']),N=64,M=64,device='cuda')
    common=sample_draw(noise,system,make_generator(116000));checks=[]
    for name in NAMES:
        chosen=next(t for t in inv['pilot_tiles'] if t['name']==name);i=chosen['id']
        phases=qphases[i] if i<81 else np.load(run/f'phase_tile{i}.npy')
        with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(phases).to('cuda'))
        draw=sample_draw(noise,system,make_generator(116000+i));draw=replace(draw,level_offsets=common.level_offsets,wavelength=common.wavelength)
        with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
        path=qrun/f'C_os8_device0_tile{i}.npy' if i<81 else run/f'C_os8_tile{i}.npy';stored=np.load(path)
        maximum=float(np.max(np.abs(C-stored)));assert np.allclose(C,stored,rtol=1e-6,atol=1e-7)
        checks.append(dict(name=name,tile_id=i,maximum_complex_difference=maximum))
    result=dict(evidence='decoder_layer_coverage_sources_and_wave_recomputation',all_seven_projections=True,compiled_tiles=864,
                compiled_weights=3538944,reference_transfers_checked=1728,source_files_verified=len(files),
                maximum_transfer_singular_value=maxnorm,recomputed_reference_tiles=checks,
                independent_attention_transfers_compared=135,attention_transfer_maximum_difference=preview_max,
                independent_down_stripe_transfers_compared=24,down_stripe_transfer_maximum_difference=stripe_max,
                joint_array_controls=6,joint_grid8_to_16_largest_serial_R_difference=fine_difference,
                joint_grid16_neighbor_power_fraction=j16['off_diagonal_mode_power_over_diagonal_mode_power'],
                operating_envelope_points=len(envelope['rows']) if envelope else 0,
                phase_and_transfer_sha256=artifacts,predicted_model_tokens_per_run=303831,
                primary_matrix_passes=sum(r['passes'] for r in primary['matrix_rows']),
                primary_model_passes=primary['model_rows'][3]['matches_layer_int4'],
                receiver_option_matrix_passes=sum(r['passes'] for r in variant['matrix_rows']),
                receiver_option_model_passes=all(r['matches_layer_int4'] for r in variant['model_rows']),hardware_measurements=0)
    (OUT/'layer_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='phase_and_transfer_sha256'}))


if __name__=='__main__':main()
