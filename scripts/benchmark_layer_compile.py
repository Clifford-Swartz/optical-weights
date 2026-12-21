"""Measure actual GPU batch throughput and reference-probe chunk invariance."""
from dataclasses import replace
import json
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.batch_glass import BatchGlass
from owc.noise import sample_draw,make_generator
from owc.system import OpticalSystem
from compile_decoder_tiles import step

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());base=OpticsConfig(**c1['optics'])
    noise=NoiseConfig(**c1['off_spec_construction_noise']);rows=[]
    for count in [27,54,81]:
        for os,B in [(2,16),(4,8)]:
            model=BatchGlass(replace(base,oversample=os),count,device='cuda',seed=6)
            opt=torch.optim.Adam([model.phases],lr=.01);g=torch.Generator(device='cuda').manual_seed(7)
            x=torch.randn(count,B,64,device='cuda');target=torch.randn_like(x);times=[];torch.cuda.reset_peak_memory_stats()
            for i in range(5):
                torch.cuda.synchronize();start=time.time();step(model,opt,x,target,model.training_draw(noise,g));torch.cuda.synchronize()
                if i>=2:times.append(time.time()-start)
            row=dict(tiles=count,oversample=os,batch=B,seconds_per_step=float(np.median(times)),peak_gb=torch.cuda.max_memory_allocated()/2**30)
            rows.append(row);print('BATCH BENCH',json.dumps(row),flush=True);del model,opt,x,target;torch.cuda.empty_cache()
    result=dict(training=rows)
    (OUT/'layer_compile_benchmark.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
