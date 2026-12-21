"""Compile fixed 64-mode phase masks for the complete decoder-layer tile set.

The pilot uses training-only tune inputs. Final assessments use the reference
OpticalSystem, never the accelerated training quadrature. Existing q masks are
reused in the full-layer run. New tiles share its laser and process-level draw.
"""
from dataclasses import replace
from datetime import datetime,timezone
import argparse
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
from owc.layer_tiles import NAMES,INPUT_KEYS,tile_manifest
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def step(model,optimizer,x,target,draw):
    optimizer.zero_grad(set_to_none=True);y=model(x,draw).real
    with torch.no_grad():gain=(y*target).sum((1,2))/y.square().sum((1,2)).clamp_min(1e-30)
    losses=(gain[:,None,None]*y-target).square().sum((1,2))/target.square().sum((1,2)).clamp_min(1e-30)
    losses.sum().backward();optimizer.step();return float(losses.mean().detach())


def load_inputs():
    weights={n:torch.load(ROOT/f'data/matrices/smollm2/L15_{n}.pt',map_location='cpu',weights_only=False)['W'].float() for n in NAMES}
    acts={k:torch.load(ROOT/f'data/acts/smollm2/L15_{k}_train.pt',map_location='cpu',weights_only=False)['X'].float() for k in set(INPUT_KEYS.values())}
    return weights,acts


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--steps',type=int,default=1500)
    ap.add_argument('--refine',type=int,default=300);ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--refine-batch',type=int,default=8);ap.add_argument('--group',type=int,default=27)
    a=ap.parse_args();torch.set_num_threads(2);start=time.time();c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    weights,acts=load_inputs();shapes={n:list(w.shape) for n,w in weights.items()};manifest=tile_manifest(shapes)
    inventory=json.loads((OUT/'layer_inventory.json').read_text())
    tiles=inventory['pilot_tiles'] if a.pilot else [t for t in manifest if t['name']!='q_proj']
    sources=[Path(__file__),ROOT/'owc/batch_glass.py',ROOT/'owc/edge_fast.py',ROOT/'owc/layer_tiles.py',ROOT/'owc/system.py',
             ROOT/'owc/noise.py',ROOT/'owc/candidate.py',ROOT/'owc/baselines.py',ROOT/'configs/candidate_c1.json',OUT/'layer_inventory.json']
    sources += [ROOT/f'data/matrices/smollm2/L15_{n}.pt' for n in NAMES]
    sources += [ROOT/f'data/acts/smollm2/L15_{k}_train.pt' for k in acts]
    spec=dict(pilot=a.pilot,steps=a.steps,refine=a.refine,batch=a.batch,refine_batch=a.refine_batch,group=a.group,
              training=[0,2048],tuning=[2048,2304],calibration=[2304,4352],tile_ids=[t['id'] for t in tiles],
              phase_initialization_seed=171000,training_noise='C1 broader profile',
              final_construction='C1 nominal; global process and wavelength shared with q machine 0',
              source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources})
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    run=ROOT/'runs/_decoder_tiles'/key;run.mkdir(parents=True,exist_ok=True)
    output=OUT/('layer_compiler_pilot.json' if a.pilot else 'layer_compiled.json')
    result=dict(evidence='training_only_mixed_projection_compiler_pilot' if a.pilot else 'compiled_decoder_layer_tiles',
                experiment_key=key,specification=spec,completed_tiles=0,total_new_tiles=len(tiles),tiles=tiles,rows=[],groups=[])
    def save():
        result['seconds']=time.time()-start;result['created_utc']=datetime.now(timezone.utc).isoformat()
        output.write_text(json.dumps(result,indent=2,allow_nan=False))
    save();noise=NoiseConfig(**c1['off_spec_construction_noise']);base=OpticsConfig(**c1['optics'])
    for begin in range(0,len(tiles),a.group):
        group=tiles[begin:begin+a.group];count=len(group);dest=run/f'group{begin}';dest.mkdir(exist_ok=True)
        done=dest/'phases.npy';stage_start=time.time()
        if done.exists():
            print('CACHED',begin,count,flush=True)
        else:
            xs=torch.stack([acts[INPUT_KEYS[t['name']]][:2048,t['col']:t['col']+64] for t in group]).to('cuda')
            ws=torch.stack([weights[t['name']][t['row']:t['row']+64,t['col']:t['col']+64] for t in group]).to('cuda')
            initial=None
            for os,steps,B,lr in [(2,a.steps,a.batch,.05),(4,a.refine,a.refine_batch,.01)]:
                model=BatchGlass(replace(base,oversample=os),count,device='cuda',seed=171000+begin)
                if initial is not None:
                    with torch.no_grad():model.phases.copy_(initial.to('cuda'))
                optimizer=torch.optim.Adam([model.phases],lr=lr);g=torch.Generator(device='cuda').manual_seed(173000+begin+os)
                checkpoint=dest/f'os{os}.pt';first=0
                if checkpoint.exists():
                    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
                    with torch.no_grad():model.phases.copy_(state['phases'].to('cuda'))
                    optimizer.load_state_dict(state['optimizer']);g.set_state(state['rng']);first=state['step']
                timer=time.time()
                for i in range(first,steps):
                    warm=min(1.,(i+1)/(50 if os==2 else 30));rate=lr*warm*(.05+.95*.5*(1+math.cos(math.pi*i/max(1,steps))))
                    for p in optimizer.param_groups:p['lr']=rate
                    model.beta=quant_beta(i,steps,16,.3,.7) if os==2 else 1.
                    index=torch.randint(2048,(B,),device='cuda',generator=g);x=xs[:,index,:]
                    target=torch.einsum('tbn,tmn->tbm',x,ws)
                    loss=step(model,optimizer,x,target,model.training_draw(noise,g))
                    if (i+1)%100==0 or i+1==steps:print('TRAIN',begin,'os',os,i+1,'/',steps,'loss',round(loss,6),'seconds',round(time.time()-timer,1),flush=True)
                    if (i+1)%500==0 or i+1==steps:
                        torch.save(dict(phases=model.phases.detach().cpu(),optimizer=optimizer.state_dict(),rng=g.get_state(),step=i+1),checkpoint)
                initial=model.phases.detach().cpu().clone();del model,optimizer;torch.cuda.empty_cache()
            np.save(done,initial.numpy());del xs,ws;torch.cuda.empty_cache()
        phases=np.load(done)
        for j,t in enumerate(group):np.save(run/f"phase_tile{t['id']}.npy",phases[j])
        result['completed_tiles']+=count;result['groups'].append(dict(begin=begin,count=count,seconds=time.time()-stage_start));save()
    settings=BlockSettings(**c1['readout']);nominal=NoiseConfig(**c1['nominal_construction_noise'])
    rng=np.random.default_rng(114000);enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    for os in [4,8]:
        system=OpticalSystem(replace(base,oversample=os),N=64,M=64,device='cuda')
        common=sample_draw(nominal,system,make_generator(116000))
        for t in tiles:
            i=t['id'];cached=run/f'C_os{os}_tile{i}.npy'
            if cached.exists():cm=np.load(cached)
            else:
                with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(np.load(run/f'phase_tile{i}.npy')).to('cuda'))
                draw=sample_draw(nominal,system,make_generator(116000+i))
                draw=replace(draw,level_offsets=common.level_offsets,wavelength=common.wavelength)
                with torch.no_grad():cm=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
                np.save(cached,cm)
            if a.pilot:
                n=t['name'];r,c=t['row'],t['col'];wt=weights[n][r:r+64,c:c+64].double().numpy()
                cal=acts[INPUT_KEYS[n]][2304:4352,c:c+64].double().numpy();x=acts[INPUT_KEYS[n]][2048:2304,c:c+64]
                # INT4 is quantized in full projection g128 groups, then sliced.
                w4=quantize_rtn(weights[n],4,group_size=128)[r:r+64,c:c+64].double().numpy()
                target=x.double().numpy()@wt.T;e4=relative_error(x.double().numpy()@w4.T,target)
                factory=factory_calibration(cm,enc,cal,cal@wt.T,settings)
                block=FrozenOpticalBlock(cm,enc,factory,settings,seed=175000+i)
                with torch.no_grad():pred=block(x).double().numpy()
                err=relative_error(pred,target)
                row=dict(tile_id=i,name=n,oversample=os,error=err,int4_error=e4,int4_ratio=err/e4)
                if n=='q_proj':
                    old=json.loads((OUT/'projection_tiled_compiled.json').read_text())
                    oldC=np.load(ROOT/f"runs/_projection_tiles/{old['experiment_key']}/C_os{os}_device0_tile{i}.npy")
                    f=factory_calibration(oldC,enc,cal,cal@wt.T,settings);b=FrozenOpticalBlock(oldC,enc,f,settings,seed=175000+i)
                    with torch.no_grad():row['prior_q_ratio']=relative_error(b(x).double().numpy(),target)/e4
                result['rows'].append(row);print('TUNE',i,n,'os',os,'R',round(err/e4,4),flush=True)
                save()
        del system;torch.cuda.empty_cache()
    result['reference_transfers_complete']=True;save();print('FINISHED',key,'seconds',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
