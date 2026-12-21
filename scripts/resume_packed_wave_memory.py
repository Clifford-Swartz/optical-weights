"""Reuse execution-equivalent checkpoint columns with a smaller GPU probe batch.

The frozen physical solver, masks, geometry and configuration are unchanged.
Verify a fresh source0 against the partial old batch2 result before copying any
columns into the batch1 cache key. Completed module metadata is never modified.
"""
import gc
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from propagate_packed_layer import ROOT,OUT,setup,sha


def main():
    torch.set_num_threads(2);missing=[m for m in range(54) if not (OUT/f'm{m:02d}_os8.json').exists()]
    assert missing;mid=missing[0];module,spec,sheet,sources=setup(mid,8)
    campaign=ROOT/'scripts/run_packed_wave_campaign.py';sources[str(campaign.relative_to(ROOT))]=sha(campaign);spec['source_sha256']=sources
    spec['chunk_execution']=2;old_key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    spec['chunk_execution']=1;new_key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    old=ROOT/'runs/_packed_p2'/old_key;new=ROOT/'runs/_packed_p2'/new_key;assert old.exists()
    reference=np.load(old/'source0.npy');torch.cuda.synchronize();start=time.time()
    actual=module.matrix(input_tiles=[0],chunk=1)[:,:64].cpu().numpy();torch.cuda.synchronize()
    difference=float(np.max(abs(actual-reference)));assert difference<1e-7
    seconds=time.time()-start;new.mkdir(exist_ok=True);copied=[];incomplete=[]
    for i in range(16):
        path=old/f'source{i}.npy'
        if not path.exists():continue
        try:part=np.load(path);assert part.shape==(1024,64) and np.isfinite(part).all()
        except (ValueError,EOFError,AssertionError):incomplete.append(i);continue
        np.save(new/path.name,part);assert np.array_equal(np.load(new/path.name),part);copied.append(i)
    record=dict(reason='A separate native GPU workload filled VRAM; reduce our probe batch without changing physics',module=mid,
        old_chunk=2,new_chunk=1,old_key=old_key,new_key=new_key,copied_sources=copied,skipped_incomplete_sources=incomplete,
        fresh_source0_seconds=seconds,maximum_field_difference=difference,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),campaign,ROOT/'configs/packed_layer_p2.json']})
    (OUT/'execution_memory_resume.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
    module.stack.prop.clear_cache();module.local.stack.prop.clear_cache();del module;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
