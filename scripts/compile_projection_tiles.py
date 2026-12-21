"""Compile all 81 C1-sized weight tiles, then score their full electronic sum.

Batched training is cross-checked against OpticalSystem. Final transfers and
construction draws use the reference solver. Every tile has its own readout;
the physical 64-channel encoder is reused across input groups. Shared laser and
etch-level offsets are common to a machine; geometric/pixel errors are per tile.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from owc.config import OpticsConfig,NoiseConfig
from owc.batch_glass import BatchGlass
from owc.compile import quant_beta
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.projection import TileProjection,resources
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def step(model,optimizer,x,target,draw):
    optimizer.zero_grad(set_to_none=True);y=model(x,draw).real
    with torch.no_grad():gain=(y*target).sum((1,2))/y.square().sum((1,2)).clamp_min(1e-30)
    losses=(gain[:,None,None]*y-target).square().sum((1,2))/target.square().sum((1,2)).clamp_min(1e-30)
    losses.sum().backward();optimizer.step();return float(losses.mean().detach())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--benchmark',action='store_true');ap.add_argument('--group',type=int,default=27)
    ap.add_argument('--steps',type=int,default=3000);ap.add_argument('--refine',type=int,default=600);ap.add_argument('--draws',type=int,default=4)
    a=ap.parse_args();torch.set_num_threads(2);start=time.time();c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    base=replace(OpticsConfig(**c1['optics']),oversample=2);training_noise=NoiseConfig(**c1['off_spec_construction_noise'])
    if a.benchmark:
        result=[]
        for os,B in [(2,32),(4,16)]:
            model=BatchGlass(replace(base,oversample=os),a.group,device='cuda',seed=6)
            optimizer=torch.optim.Adam([model.phases],lr=.01);g=torch.Generator(device='cuda').manual_seed(7)
            x=torch.randn(a.group,B,64,device='cuda');target=torch.randn_like(x)
            torch.cuda.reset_peak_memory_stats();durations=[]
            for i in range(5):
                torch.cuda.synchronize();t=time.time();step(model,optimizer,x,target,model.training_draw(training_noise,g));torch.cuda.synchronize()
                if i>=2:durations.append(time.time()-t)
            result.append(dict(oversample=os,batch=B,tiles=a.group,seconds_per_step=float(np.median(durations)),peak_gb=torch.cuda.max_memory_allocated()/2**30))
            print('BENCH',result[-1],flush=True);del model,optimizer,x,target;torch.cuda.empty_cache()
        (OUT/'projection_tile_benchmark.json').write_text(json.dumps(result,indent=2));return
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';ep=ROOT/'data/acts/smollm2/L15_attn_in_eval.pt'
    sources=[Path(__file__),ROOT/'owc/batch_glass.py',ROOT/'owc/edge_fast.py',ROOT/'owc/projection.py',ROOT/'owc/candidate.py',ROOT/'owc/system.py',ROOT/'owc/noise.py',wp,tp,ep,ROOT/'configs/candidate_c1.json']
    spec=dict(group=a.group,steps=a.steps,refine=a.refine,draws=a.draws,calibration=[2304,4352],training=[0,2048],
              evaluation=['validation',1024,2048],training_edge_model='narrow-edge GL8; reference cell quadrature at evaluation',
              source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources})
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    run=ROOT/'runs/_projection_tiles'/key;run.mkdir(parents=True,exist_ok=True)
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();train=torch.load(tp,map_location='cpu',weights_only=False)['X'].float()
    boxes=[(r,c,64,64) for r in range(0,576,64) for c in range(0,576,64)]
    X=train[:2048].to('cuda');all_phases=[]
    result=dict(evidence='full_81_tile_compiled_projection',experiment_key=key,specification=spec,completed_tiles=0,rows=[],resources=resources())
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
        (OUT/'projection_tiled_compiled.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for begin in range(0,81,a.group):
        group=boxes[begin:begin+a.group];count=len(group);dest=run/f'group{begin}';dest.mkdir(exist_ok=True)
        done=dest/'phases.npy'
        if done.exists():all_phases.extend(np.load(done));result['completed_tiles']+=count;save();print('CACHED',begin,count,flush=True);continue
        weight=torch.stack([W[r:r+64,c:c+64] for r,c,_,_ in group]).to('cuda')
        cols=torch.stack([torch.arange(c,c+64) for _,c,_,_ in group]).to('cuda')
        initial=None
        for os,steps,B,lr in [(2,a.steps,32,.05),(4,a.refine,16,.01)]:
            cfg=replace(base,oversample=os);model=BatchGlass(cfg,count,device='cuda',seed=110000+begin)
            if initial is not None:
                with torch.no_grad():model.phases.copy_(initial.to('cuda'))
            optimizer=torch.optim.Adam([model.phases],lr=lr);g=torch.Generator(device='cuda').manual_seed(112000+begin+os)
            checkpoint=dest/f'os{os}.pt';first=0
            if checkpoint.exists():
                state=torch.load(checkpoint,map_location='cpu',weights_only=False)
                with torch.no_grad():model.phases.copy_(state['phases'].to('cuda'))
                optimizer.load_state_dict(state['optimizer']);g.set_state(state['rng']);first=state['step']
            stage_start=time.time()
            for i in range(first,steps):
                warm=min(1.,(i+1)/(50 if os==2 else 30));rate=lr*warm*(.05+.95*.5*(1+math.cos(math.pi*i/max(1,steps))))
                for p in optimizer.param_groups:p['lr']=rate
                model.beta=quant_beta(i,steps,16,.3,.7) if os==2 else 1.
                indices=torch.randint(len(X),(B,),device='cuda',generator=g)
                x=X[indices][:,cols].permute(1,0,2).contiguous();target=torch.einsum('tbn,tmn->tbm',x,weight)
                loss=step(model,optimizer,x,target,model.training_draw(training_noise,g))
                if (i+1)%100==0 or i+1==steps:print('TRAIN',begin,'os',os,i+1,'/',steps,'mean_loss',round(loss,6),'seconds',round(time.time()-stage_start,1),flush=True)
                if (i+1)%500==0 or i+1==steps:
                    torch.save(dict(phases=model.phases.detach().cpu(),optimizer=optimizer.state_dict(),rng=g.get_state(),step=i+1),checkpoint)
            initial=model.phases.detach().cpu().clone();del model,optimizer;torch.cuda.empty_cache()
        phases=initial.numpy();np.save(done,phases);all_phases.extend(phases);result['completed_tiles']+=count;save()
    del X
    all_phases=np.stack(all_phases);np.save(run/'all_phases.npy',all_phases)
    cal=train[2304:4352].double().numpy();ev=torch.load(ep,map_location='cpu',weights_only=False)['X'][1024:2048].float()
    target=ev.double().numpy()@W.double().numpy().T;w4=quantize_rtn(W,4,group_size=128).double().numpy()
    e4=relative_error(ev.double().numpy()@w4.T,target);result['int4_error']=e4
    settings=BlockSettings(**c1['readout']);noise=NoiseConfig(**c1['nominal_construction_noise'])
    for os in [4,8]:
        for d in range(a.draws):
            factory_blocks=[];ideal_blocks=[];rng=np.random.default_rng(114000+d)
            enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
            system=OpticalSystem(replace(base,oversample=os),N=64,M=64,device='cuda')
            common=sample_draw(noise,system,make_generator(116000+d*1000))
            shared_levels=common.level_offsets;shared_wavelength=common.wavelength
            for i,(r,c,m,n) in enumerate(boxes):
                cached=run/f'C_os{os}_device{d}_tile{i}.npy'
                if cached.exists():cm=np.load(cached)
                else:
                    with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(all_phases[i]).to('cuda'))
                    draw=sample_draw(noise,system,make_generator(116000+d*1000+i))
                    draw=replace(draw,level_offsets=shared_levels,wavelength=shared_wavelength)
                    with torch.no_grad():cm=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
                    np.save(cached,cm)
                wt=W[r:r+m,c:c+n].double().numpy();ct=cal[:,c:c+n];t=ct@wt.T
                factory=factory_calibration(cm,enc,ct,t,settings)
                factory_blocks.append(FrozenOpticalBlock(cm,enc,factory,settings,seed=118000+d*1000+i))
                ideal=BlockSettings(input_bits=0,adc_bits=0,photons=0,reference_jitter_rad=0,read_noise=0)
                fc=factory_calibration(cm,np.ones(64),ct,t,ideal)
                ideal_blocks.append(FrozenOpticalBlock(cm,np.ones(64),fc,ideal))
            for io,blocks in [(False,ideal_blocks),(True,factory_blocks)]:
                projection=TileProjection(blocks,boxes,576,576)
                with torch.no_grad():pred=projection(ev).double().numpy()
                error=relative_error(pred,target);result['rows'].append(dict(oversample=os,device=d,io=io,error=error,int4_ratio=error/e4,passes=error<=e4))
                save();print('FULL TILED',os,d,'IO',io,'R',round(error/e4,4),flush=True)
            del system;torch.cuda.empty_cache()
    save();print('FINISHED TILED',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
