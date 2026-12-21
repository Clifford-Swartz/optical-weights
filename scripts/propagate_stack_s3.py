"""Joint S3 wave matrices, with exact P2-field reuse and unique new assemblies."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import argparse
import gc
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
from owc.streamed_module import StreamedModule
from owc.stacked_layer import stack_manifest
from stack_s3_common import ROOT,OUT,CONFIG,config,inputs,hashes,sha,write,checked_sources,save_array


def setup(mid,grid):
    p=config();meta=inputs();compiled=json.loads((OUT/'compiled.json').read_text());assert compiled['complete'];checked_sources(compiled['specification']['source_sha256'])
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());cfg=replace(OpticsConfig(**c1['optics']),oversample=grid,pad_factor=2);noise=NoiseConfig(**c1['nominal_construction_noise'])
    manifest=stack_manifest(meta['shapes'],p['physical_bank_order']);tiles=sorted([t for t in manifest if t['module']==mid],key=lambda t:t['port']);assert len(tiles)==16
    phases=[];paths=[Path(__file__),CONFIG,OUT/'inputs.json',OUT/'compiled.json',ROOT/'configs/candidate_c1.json',ROOT/'scripts/stack_s3_common.py',ROOT/'owc/stacked_layer.py',ROOT/'owc/packed_layer.py',ROOT/'owc/streamed_module.py']
    paths+=[ROOT/f'owc/{n}.py' for n in ['config','system','noise','shared_module','propagate','encode','detect','utils']]
    for t in tiles:
        if t['layer']==15:
            path=ROOT/'runs/_projection_tiles/d10bf9d53dca/all_phases.npy' if t['local_id']<81 else ROOT/f'runs/_decoder_tiles/1b975b34d5f0/phase_tile{t["local_id"]}.npy'
            value=np.load(path);value=value[t['local_id']] if t['local_id']<81 else value
        else:path=ROOT/compiled['layers'][str(t['layer'])][str(t['local_id'])];value=np.load(path)
        phases.append(value);paths.append(path)
    reference=OpticalSystem(cfg,N=64,M=64,device='cuda');common=sample_draw(noise,reference,make_generator(116000))
    sheet=sample_draw(noise,reference,make_generator(116000 if mid==0 else 620000+mid));sheet=replace(sheet,level_offsets=common.level_offsets,wavelength=common.wavelength)
    local=[sample_draw(noise,reference,make_generator(116000+t['id'])) for t in tiles]
    sources=hashes(paths);spec=dict(module=mid,layer=tiles[0]['layer'],grid=grid,optics=asdict(cfg),tiles=tiles,source_sha256=sources,execution='host-staged exact wave propagation',host_group=16 if grid<=8 else 4)
    return SharedPlateModule(cfg,np.asarray(phases),local,sheet,gap_pixels=64,device='cuda'),spec,sheet,sources


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--grid',type=int,choices=[4,8,12]);ap.add_argument('--module',type=int);a=ap.parse_args();torch.set_num_threads(2)
    grids=[a.grid] if a.grid else [4,8];ids=[a.module] if a.module is not None else list(range(162));start=time.time();progress=dict(stage='running',completed=0,jobs=len(grids)*len(ids))
    path=OUT/('finer_wave_progress.json' if a.grid==12 else 'wave_progress.json')
    for grid in grids:
        for mid in ids:
            output=OUT/f'b{mid:03d}_os{grid}.json'
            if output.exists():
                old=json.loads(output.read_text());checked_sources(old['source_sha256']);assert sha(ROOT/old['transfer'])==old['transfer_sha256'];progress['completed']+=1;continue
            progress.update(module=mid,grid=grid,source=None,seconds=time.time()-start);write(path,progress);timer=time.time()
            # Existing physical modules0..53 are exactly P2 layer15. Their full
            # wave matrices can be reused, with all transitive hashes checked.
            p2path=ROOT/f'reports/system_levers/packed_p2/m{mid:02d}_os{grid}.json'
            if mid<54 and p2path.exists():
                old=json.loads(p2path.read_text());checked_sources(old['source_sha256']);assert sha(ROOT/old['transfer'])==old['transfer_sha256']
                sources=dict(old['source_sha256']);sources.update(hashes([Path(__file__),CONFIG,OUT/'inputs.json',OUT/'compiled.json']))
                difference=None
                if mid==0:
                    module,spec,sheet,extra=setup(mid,grid);stream=StreamedModule(module,16 if grid<=8 else 4)
                    actual=stream.matrix_source(0).numpy();expected=np.load(ROOT/old['transfer'])[:,:64];difference=float(np.max(abs(actual-expected)));assert difference<1e-7
                    sources.update(extra);del stream,module;gc.collect();torch.cuda.empty_cache()
                record=dict(old,source_sha256=sources,reused_from=str(p2path.relative_to(ROOT)),reuse_source0_maximum_difference=difference)
            else:
                module,spec,sheet,sources=setup(mid,grid);key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12];run=ROOT/'runs/_stack_s3_wave'/key;run.mkdir(parents=True,exist_ok=True)
                stream=StreamedModule(module,spec['host_group']);torch.cuda.reset_peak_memory_stats()
                for port in range(16):
                    part=run/f'source{port}.npy'
                    if not part.exists():save_array(part,stream.matrix_source(port).numpy())
                    progress.update(source=port,seconds=time.time()-start,module_seconds=time.time()-timer);write(path,progress)
                    print('S3 WAVE',mid,grid,port,round(time.time()-timer,1),flush=True)
                C=np.concatenate([np.load(run/f'source{i}.npy') for i in range(16)],axis=1);save_array(run/'C.npy',C);maximum=float(np.linalg.svd(C,compute_uv=False)[0]);assert maximum<=1.0001
                gaps=[g*float(s) for g,s in zip(module.cfg.gaps(),sheet.gap_scale)]
                record=dict(experiment_key=key,specification=spec,source_sha256=sources,transfer=str((run/'C.npy').relative_to(ROOT)),transfer_sha256=sha(run/'C.npy'),complete=True,maximum_singular_value=maximum,
                    physical_gaps_m=gaps,wavelength_m=module.wavelength,modeled_carrier_phase_rad=float(np.angle(np.exp(2j*np.pi*sum(gaps)/module.wavelength))),
                    shared_shifts=torch.as_tensor(sheet.shifts).tolist(),shared_rotations=torch.as_tensor(sheet.rotations).tolist(),peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30)
                del stream,module;gc.collect();torch.cuda.empty_cache()
            record.update(global_module=mid,grid=grid,seconds=time.time()-timer,created_utc=datetime.now(timezone.utc).isoformat());write(output,record);progress['completed']+=1;write(path,progress)
            print('S3 MODULE COMPLETE',mid,grid,flush=True)
    progress.update(stage='complete',seconds=time.time()-start);write(path,progress)


if __name__=='__main__':main()
