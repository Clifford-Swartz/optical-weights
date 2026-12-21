"""M1 per-assembly combined sheet/fabrication/crosstalk assay, resumable by source.

All input routes are illuminated serially; only their own receiver is accepted.
Whole-module matrices retain off-diagonal blocks as leakage diagnostics.
Nominal calibration is frozen for post-calibration drift and reference controls.
"""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.candidate import BlockSettings
from owc.baselines import quantize_rtn
from owc.shared_module import SharedPlateModule,internal_plate_drift,reference_path_phase
from owc.module_assay import factory_records,patch_scores

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers/module_m1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def result_name(side,assembly,os,pad,scale,condition):
    return f's{side}_a{assembly}_os{os}_p{pad}_g{scale:g}_{condition}.json'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--side',type=int,choices=[2,4],required=True);ap.add_argument('--assembly',type=int,default=0)
    ap.add_argument('--oversample',type=int,default=8);ap.add_argument('--pad-factor',type=int,default=2)
    ap.add_argument('--geometry-scale',type=float,default=1.);ap.add_argument('--condition',choices=['nominal','drift','clear','isolated'],default='nominal')
    ap.add_argument('--sources');ap.add_argument('--chunk',type=int,default=1);a=ap.parse_args();torch.set_num_threads(2);start=time.time();OUT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((ROOT/'configs/module_m1.json').read_text());c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    cfg=replace(OpticsConfig(**c1['optics']),oversample=a.oversample,pad_factor=a.pad_factor);noise=NoiseConfig(**c1['nominal_construction_noise'])
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    phasefile=ROOT/protocol['phase_source'];ids=[r*9+c for r in range(a.side) for c in range(a.side)];phases=np.load(phasefile)[ids]
    sources=[Path(__file__),ROOT/'owc/shared_module.py',ROOT/'owc/module_assay.py',ROOT/'owc/candidate.py',ROOT/'owc/projection.py',
             ROOT/'owc/system.py',ROOT/'owc/config.py',ROOT/'owc/noise.py',ROOT/'owc/encode.py',ROOT/'owc/detect.py',ROOT/'owc/propagate.py',ROOT/'owc/utils.py',
             ROOT/'owc/baselines.py',ROOT/'owc/levers.py',ROOT/'configs/candidate_c1.json',ROOT/'configs/module_m1.json',phasefile,wp,tp,vp]
    common_seed=116000 if a.assembly==0 else 221000+a.assembly*1000
    ref=OpticalSystem(cfg,N=64,M=64,device='cuda');sheet=sample_draw(noise,ref,make_generator(common_seed))
    sheet=replace(sheet,shifts=sheet.shifts*a.geometry_scale,rotations=sheet.rotations*a.geometry_scale,
                  gap_scale=1+(sheet.gap_scale-1)*a.geometry_scale)
    fab=[sample_draw(noise,ref,make_generator(common_seed+i)) for i in ids]
    geometry=sheet
    if a.condition=='drift':
        extra=sample_draw(noise,ref,make_generator(260000+a.assembly));rng=np.random.default_rng(261000+a.assembly)
        dz=rng.uniform(-1,1,cfg.K)*cfg.gaps()[0]*noise.gap_rel*.5
        geometry=internal_plate_drift(sheet,extra.shifts*.5,extra.rotations*.5,dz,cfg.gaps())
    spec=dict(side=a.side,assembly=a.assembly,optics=asdict(cfg),geometry_scale=a.geometry_scale,condition=a.condition,
              tile_ids=ids,gap_phase_pixels=protocol['gap_phase_pixels'],common_seed=common_seed,
              source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources})
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12];run=ROOT/'runs/_shared_module'/key;run.mkdir(parents=True,exist_ok=True)
    output=OUT/result_name(a.side,a.assembly,a.oversample,a.pad_factor,a.geometry_scale,a.condition)
    module=SharedPlateModule(cfg,phases,fab,sheet,gap_pixels=protocol['gap_phase_pixels'],device='cuda',clear_gaps=a.condition=='clear')
    selected=list(range(a.side*a.side)) if a.sources is None else [int(i) for i in a.sources.split(',')]
    if any(i<0 or i>=a.side*a.side for i in selected):raise ValueError('source outside module')
    prepared=None if a.condition=='isolated' else module.prepare(geometry=geometry)
    torch.cuda.reset_peak_memory_stats();timings=[]
    for i in selected:
        path=run/f'source{i}.npy'
        if not path.exists():
            torch.cuda.synchronize();timer=time.time()
            C=module.matrix(geometry=geometry,present=[i] if a.condition=='isolated' else None,input_tiles=[i],chunk=a.chunk,prepared=prepared)
            part=C[:,i*64:(i+1)*64].cpu().numpy().copy();np.save(path,part)
            torch.cuda.synchronize();timings.append(time.time()-timer);del C
        print('MODULE WAVE',a.side,a.assembly,'os',a.oversample,a.condition,'source',i,'/',a.side*a.side,'seconds',round(time.time()-start,1),flush=True)
    complete=all((run/f'source{i}.npy').exists() for i in range(a.side*a.side))
    result=dict(evidence='combined_shared_sheet_module',experiment_key=key,specification=spec,complete=complete,
                selected_sources=selected,completed_sources=sum((run/f'source{i}.npy').exists() for i in range(a.side*a.side)),
                seconds=time.time()-start,seconds_per_new_source=float(np.mean(timings)) if timings else None,
                peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,rows=[],reference_controls=[],hardware_measurements=0)
    if not complete:
        result['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in sources}
        output.write_text(json.dumps(result,indent=2));print('MODULE PARTIAL',json.dumps({k:v for k,v in result.items() if k not in ['specification','source_sha256']}),flush=True);return
    C=np.concatenate([np.load(run/f'source{i}.npy') for i in range(a.side*a.side)],axis=1);np.save(run/'C.npy',C);sources.append(run/'C.npy')
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();W4=quantize_rtn(W,4,group_size=128).double().numpy();W=W.double().numpy()
    train=torch.load(tp,map_location='cpu',weights_only=False)['X'].float();cal=train[2304:4352].double().numpy()
    x=torch.load(vp,map_location='cpu',weights_only=False)['X'][1024:2048].float().numpy()
    rng=np.random.default_rng(114000);encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    settings=BlockSettings(**protocol['receiver'])
    records=factory_records(C,a.side,W,cal,encoder,settings)
    frozen=records
    if a.condition=='drift':
        baseline=OUT/result_name(a.side,a.assembly,a.oversample,a.pad_factor,a.geometry_scale,'nominal')
        meta=json.loads(baseline.read_text());calpath=ROOT/meta['calibration_file'];frozen=json.loads(calpath.read_text())['records'];sources.extend([baseline,calpath])
        result['calibration_policy']='Frozen nominal-assembly calibration; no fitting after drift'
        result['retuned_training_control']=patch_scores(C,a.side,W,W4,x,encoder,records,settings,a.assembly)
    else:result['calibration_policy']='Factory training calibration at this static assembled state; frozen on validation'
    calpath=run/'factory_calibration.json';calpath.write_text(json.dumps(dict(settings=asdict(settings),records=frozen),indent=2));sources.append(calpath)
    result['calibration_file']=str(calpath.relative_to(ROOT));result['rows']=patch_scores(C,a.side,W,W4,x,encoder,frozen,settings,a.assembly)
    if a.condition=='nominal':
        for nm in protocol['reference_drift_controls_nm']:
            if nm==0:continue
            phased=C*reference_path_phase(nm*1e-9,module.wavelength)
            result['reference_controls'].append(dict(reference_path_change_nm=nm,metrics=patch_scores(phased,a.side,W,W4,x,encoder,frozen,settings,a.assembly)))
    diagonal=np.zeros_like(C)
    for i in range(a.side*a.side):diagonal[i*64:(i+1)*64,i*64:(i+1)*64]=C[i*64:(i+1)*64,i*64:(i+1)*64]
    result['neighbor_mode_power_fraction']=float(np.sum(np.abs(C-diagonal)**2)/np.sum(np.abs(diagonal)**2))
    if a.condition!='isolated':
        result['maximum_transfer_singular_value']=float(np.linalg.svd(C,compute_uv=False)[0]);assert result['maximum_transfer_singular_value']<=1.0001
    result['shared_shift_phase_pixels']=torch.as_tensor(geometry.shifts).tolist();result['shared_rotation_rad']=torch.as_tensor(geometry.rotations).tolist()
    result['physical_gaps_m']=[g*float(s) for g,s in zip(cfg.gaps(),geometry.gap_scale)];result['wavelength_m']=module.wavelength
    result['seconds']=time.time()-start;result['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in sources}
    output.write_text(json.dumps(result,indent=2,allow_nan=False));print('MODULE SCORE',a.side,a.assembly,a.oversample,a.condition,'Rfull',result['rows']['full']['median_ratio'],'Rcore',result['rows']['matched_core']['median_ratio'],'seconds',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
