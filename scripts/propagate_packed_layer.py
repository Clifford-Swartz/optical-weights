"""P2 resumable full-wave matrices for all 54 packed modules; no mask retraining."""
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
from owc.shared_module import SharedPlateModule
from owc.packed_layer import packed_manifest,module_tiles

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers/packed_p2'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def setup(mid,os):
    cfgpath=ROOT/'configs/packed_layer_p2.json';p=json.loads(cfgpath.read_text());c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    inventory=json.loads((ROOT/'reports/system_levers/layer_inventory.json').read_text());manifest=packed_manifest(inventory['shapes']);tiles=module_tiles(manifest,mid)
    cfg=replace(OpticsConfig(**c1['optics']),oversample=os,pad_factor=2);noise=NoiseConfig(**c1['nominal_construction_noise'])
    sources=[Path(__file__),ROOT/'owc/packed_layer.py',cfgpath,ROOT/'configs/candidate_c1.json',ROOT/'reports/system_levers/layer_inventory.json']
    sources += [ROOT/f'owc/{name}.py' for name in ['shared_module','system','config','noise','encode','detect','propagate','utils']]
    old=ROOT/'runs/_projection_tiles/d10bf9d53dca/all_phases.npy';phases=[]
    for tile in tiles:
        path=old if tile['id']<81 else ROOT/f'runs/_decoder_tiles/1b975b34d5f0/phase_tile{tile["id"]}.npy'
        value=np.load(path);phases.append(value[tile['id']] if tile['id']<81 else value);sources.append(path)
    ref=OpticalSystem(cfg,N=64,M=64,device='cuda');common=sample_draw(noise,ref,make_generator(116000))
    sheet=sample_draw(noise,ref,make_generator(116000 if mid==0 else 620000+mid))
    sheet=replace(sheet,level_offsets=common.level_offsets,wavelength=common.wavelength)
    local=[sample_draw(noise,ref,make_generator(116000+t['id'])) for t in tiles]
    hashes={str(path.relative_to(ROOT)):sha(path) for path in set(sources)}
    spec=dict(module=mid,oversample=os,chunk_execution=None,optics=asdict(cfg),tiles=tiles,source_sha256=hashes)
    module=SharedPlateModule(cfg,np.asarray(phases),local,sheet,gap_pixels=64,device='cuda')
    return module,spec,sheet,hashes


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--module',type=int,required=True);ap.add_argument('--oversample',type=int,default=8,choices=[4,8,12]);ap.add_argument('--chunk',type=int,default=4,choices=[1,2,4])
    ap.add_argument('--benchmark',action='store_true');a=ap.parse_args();torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True);begin=time.time()
    module,spec,sheet,hashes=setup(a.module,a.oversample);prepared=module.prepare()
    if a.benchmark:
        rows=[];reference=None
        for chunk in [1,2,4]:
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.time()
            C=module.matrix(input_tiles=[0],chunk=chunk,prepared=prepared)[:,:64].cpu().numpy();torch.cuda.synchronize()
            if reference is None:reference=C.copy()
            difference=float(np.linalg.norm(C-reference)/np.linalg.norm(reference));assert difference<1e-5
            rows.append(dict(chunk=chunk,seconds=time.time()-start,peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,relative_field_difference=difference))
            print('P2 BENCH',json.dumps(rows[-1]),flush=True)
        (OUT/f'benchmark_os{a.oversample}.json').write_text(json.dumps(dict(module=a.module,rows=rows,source_sha256=hashes),indent=2));return
    spec['chunk_execution']=a.chunk;key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12];run=ROOT/'runs/_packed_p2'/key;run.mkdir(parents=True,exist_ok=True)
    resultpath=OUT/f'm{a.module:02d}_os{a.oversample}.json'
    if resultpath.exists():
        old=json.loads(resultpath.read_text());assert old['experiment_key']==key,'execution/source version changed within P2'
    # Reuse only the exact M1 anchor, after one independently propagated source.
    anchor_path=ROOT/f'reports/system_levers/module_m1/s4_a0_os{a.oversample}_p2_g1_nominal.json';reuse=a.module==0 and anchor_path.exists()
    if reuse and not all((run/f'source{i}.npy').exists() for i in range(16)):
        anchor=json.loads(anchor_path.read_text())
        for name,digest in anchor['source_sha256'].items():assert sha(ROOT/name)==digest,'changed M1 anchor source '+name
        anchorC=np.load(ROOT/'runs/_shared_module'/anchor['experiment_key']/'C.npy')
        actual=module.matrix(input_tiles=[0],chunk=a.chunk,prepared=prepared)[:,:64].cpu().numpy()
        error=float(np.max(abs(actual-anchorC[:,:64])));assert error<1e-7,'M1 anchor is not the same physical construction'
        for i in range(16):np.save(run/f'source{i}.npy',anchorC[:,i*64:(i+1)*64])
        print('P2 ANCHOR VERIFIED',a.oversample,error,flush=True)
    torch.cuda.reset_peak_memory_stats()
    for i in range(16):
        path=run/f'source{i}.npy'
        if not path.exists():
            C=module.matrix(input_tiles=[i],chunk=a.chunk,prepared=prepared)[:,i*64:(i+1)*64].cpu().numpy();np.save(path,C)
        print('P2 WAVE',a.module,'os',a.oversample,'source',i,'/16 seconds',round(time.time()-begin,1),flush=True)
    C=np.concatenate([np.load(run/f'source{i}.npy') for i in range(16)],axis=1);np.save(run/'C.npy',C)
    smax=float(np.linalg.svd(C,compute_uv=False)[0]);assert smax<=1.0001
    result=dict(experiment_key=key,specification=spec,source_sha256=hashes,transfer=str((run/'C.npy').relative_to(ROOT)),transfer_sha256=sha(run/'C.npy'),
                complete=True,maximum_singular_value=smax,shared_shifts=torch.as_tensor(sheet.shifts).tolist(),shared_rotations=torch.as_tensor(sheet.rotations).tolist(),
                physical_gaps_m=[g*float(s) for g,s in zip(module.cfg.gaps(),sheet.gap_scale)],wavelength_m=module.wavelength,
                peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-begin,anchor_reused=reuse,created_utc=datetime.now(timezone.utc).isoformat())
    resultpath.write_text(json.dumps(result,indent=2,allow_nan=False));print('P2 MODULE COMPLETE',a.module,a.oversample,round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
