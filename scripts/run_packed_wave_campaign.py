"""P2 persistent GPU process, coarse and reference matrices for all modules."""
from datetime import datetime,timezone
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from propagate_packed_layer import setup,sha,ROOT,OUT


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--grids',default='4,8');ap.add_argument('--modules',default=','.join(map(str,range(54))))
    ap.add_argument('--chunk',type=int,default=2,choices=[1,2,4]);a=ap.parse_args();torch.set_num_threads(2);OUT.mkdir(parents=True,exist_ok=True)
    jobs=[(os,mid) for os in map(int,a.grids.split(',')) for mid in map(int,a.modules.split(','))];begin=time.time()
    progress=dict(stage='running',jobs=len(jobs),completed=0,completed_modules=[],chunk=a.chunk)
    path=OUT/'wave_progress.json'
    for os,mid in jobs:
        module_start=time.time();module,spec,sheet,sources=setup(mid,os)
        sources[str(Path(__file__).relative_to(ROOT))]=sha(__file__);spec['source_sha256']=sources;spec['chunk_execution']=a.chunk
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
        run=ROOT/'runs/_packed_p2'/key;run.mkdir(parents=True,exist_ok=True);resultpath=OUT/f'm{mid:02d}_os{os}.json'
        if resultpath.exists():
            existing=json.loads(resultpath.read_text());assert existing['experiment_key']==key,'P2 source/execution changed'
            assert sha(ROOT/existing['transfer'])==existing['transfer_sha256'];complete=True
        else:complete=False
        progress.update(module=mid,oversample=os,seconds=time.time()-begin,updated_utc=datetime.now(timezone.utc).isoformat());path.write_text(json.dumps(progress,indent=2))
        if not complete:
            prepared=module.prepare();anchorpath=ROOT/f'reports/system_levers/module_m1/s4_a0_os{os}_p2_g1_nominal.json';reuse=mid==0 and anchorpath.exists()
            if reuse and not all((run/f'source{i}.npy').exists() for i in range(16)):
                anchor=json.loads(anchorpath.read_text())
                for name,digest in anchor['source_sha256'].items():assert sha(ROOT/name)==digest,'changed anchor '+name
                sourcepath=ROOT/'runs/_shared_module'/anchor['experiment_key']/'C.npy';anchorC=np.load(sourcepath)
                actual=module.matrix(input_tiles=[0],chunk=a.chunk,prepared=prepared)[:,:64].cpu().numpy()
                error=float(np.max(abs(actual-anchorC[:,:64])));assert error<1e-7
                for i in range(16):np.save(run/f'source{i}.npy',anchorC[:,i*64:(i+1)*64])
                print('P2 REUSED ANCHOR',os,'max difference',error,flush=True)
            torch.cuda.reset_peak_memory_stats()
            for i in range(16):
                sourcefile=run/f'source{i}.npy'
                if not sourcefile.exists():
                    C=module.matrix(input_tiles=[i],chunk=a.chunk,prepared=prepared)[:,i*64:(i+1)*64].cpu().numpy();np.save(sourcefile,C)
                progress.update(source=i,seconds=time.time()-begin,module_seconds=time.time()-module_start,updated_utc=datetime.now(timezone.utc).isoformat());path.write_text(json.dumps(progress,indent=2))
                print('P2 WAVE',mid,'grid',os,'source',i,'seconds',round(time.time()-module_start,1),flush=True)
            C=np.concatenate([np.load(run/f'source{i}.npy') for i in range(16)],axis=1);np.save(run/'C.npy',C)
            smax=float(np.linalg.svd(C,compute_uv=False)[0]);assert smax<=1.0001
            gaps=[g*float(s) for g,s in zip(module.cfg.gaps(),sheet.gap_scale)]
            carrier=2*np.pi*sum(gaps)/module.wavelength;phase=float(np.angle(np.exp(1j*carrier)))
            result=dict(experiment_key=key,specification=spec,source_sha256=sources,transfer=str((run/'C.npy').relative_to(ROOT)),transfer_sha256=sha(run/'C.npy'),
                complete=True,maximum_singular_value=smax,shared_shifts=torch.as_tensor(sheet.shifts).tolist(),shared_rotations=torch.as_tensor(sheet.rotations).tolist(),
                physical_gaps_m=gaps,wavelength_m=module.wavelength,modeled_carrier_phase_rad=phase,
                peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-module_start,anchor_reused=reuse,created_utc=datetime.now(timezone.utc).isoformat())
            resultpath.write_text(json.dumps(result,indent=2,allow_nan=False));del prepared
        progress['completed']+=1;progress['completed_modules'].append(dict(module=mid,grid=os));progress.update(seconds=time.time()-begin,updated_utc=datetime.now(timezone.utc).isoformat());path.write_text(json.dumps(progress,indent=2))
        print('P2 MODULE DONE',progress['completed'],'/',len(jobs),mid,os,'total seconds',round(time.time()-begin,1),flush=True)
        module.stack.prop.clear_cache();module.local.stack.prop.clear_cache();del module;gc.collect();torch.cuda.empty_cache()
    progress.update(stage='complete',seconds=time.time()-begin);path.write_text(json.dumps(progress,indent=2));print('P2 WAVES COMPLETE',flush=True)


if __name__=='__main__':main()
