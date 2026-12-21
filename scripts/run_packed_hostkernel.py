"""Exact P2 fields with strip-wise FFT execution under shared GPU memory load."""
from datetime import datetime,timezone
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from propagate_packed_layer import ROOT,OUT,setup,sha
import owc.streamed_module as streamed
from owc.host_kernel_fft import HostKernel,propagate_segment_host_kernel


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--grid',type=int,default=8,choices=[8,12]);ap.add_argument('--module',type=int);ap.add_argument('--benchmark',action='store_true');a=ap.parse_args();torch.set_num_threads(2)
    streamed.propagate_segment=propagate_segment_host_kernel
    ids=[a.module] if a.module is not None else [m for m in range(54) if not (OUT/f'm{m:02d}_os{a.grid}.json').exists()]
    begin=time.time();progress=dict(stage='running',implementation='host-staged exact separable propagation',grid=a.grid,jobs=len(ids),completed=0)
    progress_path=OUT/('wave_progress.json' if a.grid==8 and not a.benchmark else 'hostkernel_finer_progress.json')
    for mid in ids:
        if (OUT/f'm{mid:02d}_os{a.grid}.json').exists() and not a.benchmark:continue
        start=time.time();module,spec,sheet,sources=setup(mid,a.grid)
        for p in [Path(__file__),ROOT/'owc/streamed_module.py',ROOT/'owc/separable_fft.py',ROOT/'owc/host_kernel_fft.py']:sources[str(p.relative_to(ROOT))]=sha(p)
        group=16 if a.grid==8 else 4;spec.update(chunk_execution=1,implementation='host-staged-host-kernel-fft',host_group=group,fft_strip_rows=128,source_sha256=sources)
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12];run=ROOT/'runs/_packed_p2_hostkernel'/key;run.mkdir(parents=True,exist_ok=True)
        stream=streamed.StreamedModule(module,group);stream.kernels=[HostKernel(k) for k in stream.kernels];module.transmissions=[];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        if a.benchmark:
            meta=json.loads((OUT/f'm{mid:02d}_os{a.grid}.json').read_text());reference=np.load(ROOT/meta['transfer'])[:,:64]
            torch.cuda.synchronize();timer=time.time();part=stream.matrix_source(0).numpy();torch.cuda.synchronize()
            maximum=float(np.max(abs(part-reference)));relative=float(np.linalg.norm(part-reference)/np.linalg.norm(reference));assert maximum<1e-7 and relative<1e-5
            record=dict(module=mid,grid=a.grid,seconds=time.time()-timer,peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gpu_gb=torch.cuda.max_memory_reserved()/2**30,
                maximum_field_difference=maximum,relative_field_difference=relative,reference=meta['transfer'],source_sha256=sources)
            (OUT/'hostkernel_benchmark.json').write_text(json.dumps(record,indent=2));print('P2 HOSTKERNEL BENCH',json.dumps(record),flush=True);return
        progress.update(module=mid,seconds=time.time()-begin);progress_path.write_text(json.dumps(progress,indent=2))
        anchorpath=ROOT/f'reports/system_levers/module_m1/s4_a0_os{a.grid}_p2_g1_nominal.json';reuse=mid==0 and anchorpath.exists()
        if reuse and not all((run/f'source{i}.npy').exists() for i in range(16)):
            anchor=json.loads(anchorpath.read_text())
            for name,digest in anchor['source_sha256'].items():assert sha(ROOT/name)==digest
            ref=np.load(ROOT/'runs/_shared_module'/anchor['experiment_key']/'C.npy')
            actual=stream.matrix_source(0).numpy();assert np.max(abs(actual-ref[:,:64]))<1e-7
            for i in range(16):np.save(run/f'source{i}.npy',ref[:,i*64:(i+1)*64])
        for port in range(16):
            path=run/f'source{port}.npy'
            if not path.exists():np.save(path,stream.matrix_source(port).numpy())
            progress.update(source=port,seconds=time.time()-begin,module_seconds=time.time()-start,updated_utc=datetime.now(timezone.utc).isoformat());progress_path.write_text(json.dumps(progress,indent=2))
            print('P2 HOSTKERNEL WAVE',mid,a.grid,port,'seconds',round(time.time()-start,1),flush=True)
        C=np.concatenate([np.load(run/f'source{i}.npy') for i in range(16)],axis=1);np.save(run/'C.npy',C);smax=float(np.linalg.svd(C,compute_uv=False)[0]);assert smax<=1.0001
        gaps=[g*float(s) for g,s in zip(module.cfg.gaps(),sheet.gap_scale)];phase=float(np.angle(np.exp(2j*np.pi*sum(gaps)/module.wavelength)))
        record=dict(experiment_key=key,specification=spec,source_sha256=sources,transfer=str((run/'C.npy').relative_to(ROOT)),transfer_sha256=sha(run/'C.npy'),
            complete=True,maximum_singular_value=smax,shared_shifts=torch.as_tensor(sheet.shifts).tolist(),shared_rotations=torch.as_tensor(sheet.rotations).tolist(),
            physical_gaps_m=gaps,wavelength_m=module.wavelength,modeled_carrier_phase_rad=phase,
            peak_gpu_gb=torch.cuda.max_memory_allocated()/2**30,seconds=time.time()-start,anchor_reused=reuse,created_utc=datetime.now(timezone.utc).isoformat())
        (OUT/f'm{mid:02d}_os{a.grid}.json').write_text(json.dumps(record,indent=2,allow_nan=False));progress['completed']+=1;progress_path.write_text(json.dumps(progress,indent=2))
        print('P2 HOSTKERNEL MODULE COMPLETE',mid,a.grid,flush=True)
        del stream,module;gc.collect();torch.cuda.empty_cache()
    progress.update(stage='complete',seconds=time.time()-begin);progress_path.write_text(json.dumps(progress,indent=2));print('P2 HOSTKERNEL CAMPAIGN COMPLETE',flush=True)


if __name__=='__main__':main()
