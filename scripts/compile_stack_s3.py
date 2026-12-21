"""Compile 1,728 new weight-specific masks; P2 layer15 masks stay untouched."""
from dataclasses import replace
import gc
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from owc.batch_glass import BatchGlass
from owc.compile import quant_beta
from owc.config import OpticsConfig,NoiseConfig
from owc.layer_tiles import INPUT_KEYS,tile_manifest
from compile_decoder_tiles import step
from stack_s3_common import ROOT,OUT,CONFIG,config,inputs,hashes,write,checked_sources,save_array,save_torch


def main():
    torch.set_num_threads(2);p=config();meta=inputs();cp=p['compiler'];c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    sources=dict(meta['source_sha256']);sources.update(hashes([OUT/'inputs.json',CONFIG,Path(__file__),ROOT/'scripts/compile_decoder_tiles.py',ROOT/'owc/batch_glass.py',ROOT/'owc/edge_fast.py',ROOT/'owc/compile.py',ROOT/'configs/candidate_c1.json']))
    sources.update(hashes([ROOT/'scripts/stack_s3_common.py']+[ROOT/f'owc/{n}.py' for n in ['config','noise','system','propagate','encode','detect','metrics','utils']]))
    spec=dict(protocol=cp,source_sha256=sources);key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:12]
    run=ROOT/'runs/_stack_s3_compile'/key;run.mkdir(parents=True,exist_ok=True);path=OUT/'compiled.json';start=time.time()
    result=dict(experiment_key=key,specification=spec,completed_tiles=0,total_new_tiles=1728,layers={},groups=[],complete=False)
    if path.exists():
        old=json.loads(path.read_text());assert old['specification']==spec,'S3 compiler source changed'
        if old['complete']:
            checked_sources(old['mask_sha256']);print('S3 COMPILER CACHED',flush=True);return
    def save():result['seconds']=time.time()-start;write(path,result)
    save();noise=NoiseConfig(**c1['off_spec_construction_noise']);base=OpticsConfig(**c1['optics']);tiles=tile_manifest(meta['shapes'])
    for layer in p['new_layers']:
        weights={n:torch.load(ROOT/fp,map_location='cpu',weights_only=False)['W'].float() for n,fp in meta['weights'][str(layer)].items()}
        acts={k:torch.load(ROOT/v['train'],map_location='cpu',weights_only=False)['X'].float() for k,v in meta['acts'][str(layer)].items()}
        result['layers'][str(layer)]={};bank=p['physical_bank_order'].index(layer)
        for begin in range(0,len(tiles),cp['group']):
            group=tiles[begin:begin+cp['group']];dest=run/f'L{layer}_g{begin}';dest.mkdir(exist_ok=True);done=dest/'phases.npy';timer=time.time()
            if not done.exists():
                xs=torch.stack([acts[INPUT_KEYS[t['name']]][:2048,t['col']:t['col']+64] for t in group]).to('cuda')
                ws=torch.stack([weights[t['name']][t['row']:t['row']+64,t['col']:t['col']+64] for t in group]).to('cuda');initial=None
                for os,steps,batch,lr in [(2,cp['steps_os2'],cp['batch_os2'],.05),(4,cp['steps_os4'],cp['batch_os4'],.01)]:
                    seed=cp['seed']+bank*100000+begin;model=BatchGlass(replace(base,oversample=os),len(group),device='cuda',seed=seed)
                    if initial is not None:
                        with torch.no_grad():model.phases.copy_(initial.to('cuda'))
                    optimizer=torch.optim.Adam([model.phases],lr=lr);g=torch.Generator(device='cuda').manual_seed(seed+2000+os);checkpoint=dest/f'os{os}.pt';first=0
                    if checkpoint.exists():
                        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
                        with torch.no_grad():model.phases.copy_(state['phases'].to('cuda'))
                        optimizer.load_state_dict(state['optimizer']);g.set_state(state['rng']);first=state['step']
                    for i in range(first,steps):
                        warm=min(1.,(i+1)/(50 if os==2 else 30));rate=lr*warm*(.05+.95*.5*(1+math.cos(math.pi*i/max(1,steps))))
                        for param in optimizer.param_groups:param['lr']=rate
                        model.beta=quant_beta(i,steps,16,.3,.7) if os==2 else 1.
                        index=torch.randint(2048,(batch,),device='cuda',generator=g);x=xs[:,index,:];target=torch.einsum('tbn,tmn->tbm',x,ws)
                        loss=step(model,optimizer,x,target,model.training_draw(noise,g))
                        if not math.isfinite(loss):raise RuntimeError('nonfinite S3 compiler loss')
                        if (i+1)%500==0 or i+1==steps:
                            save_torch(checkpoint,dict(phases=model.phases.detach().cpu(),optimizer=optimizer.state_dict(),rng=g.get_state(),step=i+1))
                            print('S3 TRAIN',layer,begin,os,i+1,loss,flush=True)
                    initial=model.phases.detach().cpu().clone();del model,optimizer;torch.cuda.empty_cache()
                save_array(done,initial.numpy());del xs,ws;torch.cuda.empty_cache()
            phases=np.load(done)
            assert phases.shape==(len(group),4,64,64) and np.isfinite(phases).all()
            for j,t in enumerate(group):
                fp=run/f'L{layer}_tile{t["id"]}.npy'
                if not fp.exists():save_array(fp,phases[j])
                else:assert np.array_equal(np.load(fp),phases[j]),'mask cache differs from completed group'
                result['layers'][str(layer)][str(t['id'])]=str(fp.relative_to(ROOT))
            result['completed_tiles']+=len(group);result['groups'].append(dict(layer=layer,begin=begin,count=len(group),seconds=time.time()-timer));save()
            print('S3 COMPILE',result['completed_tiles'],'/1728',flush=True);gc.collect()
    checked_sources(sources);result['mask_sha256']=hashes([ROOT/fp for rows in result['layers'].values() for fp in rows.values()]);result['complete']=True;save();print('S3 COMPILER COMPLETE',flush=True)


if __name__=='__main__':main()
