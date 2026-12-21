"""Integrated attention-only checkpoint, explicitly short of a complete layer."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.config import OpticsConfig,NoiseConfig
from owc.system import OpticalSystem
from owc.noise import sample_draw,make_generator
from owc.projection import TileProjection
from owc.layer_tiles import INPUT_KEYS,tile_manifest
from owc.baselines import quantize_rtn

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);start=time.time();study=json.loads((OUT/'layer_compiled.json').read_text())
    inv=json.loads((OUT/'layer_inventory.json').read_text());old=json.loads((OUT/'projection_tiled_compiled.json').read_text())
    run=ROOT/'runs/_decoder_tiles'/study['experiment_key'];qrun=ROOT/'runs/_projection_tiles'/old['experiment_key']
    cache=ROOT/'runs/_decoder_attention'/study['experiment_key'];cache.mkdir(parents=True,exist_ok=True)
    names=['q_proj','k_proj','v_proj','o_proj'];tiles=[t for t in tile_manifest(inv['shapes']) if t['name'] in names]
    if not all((run/f"phase_tile{t['id']}.npy").exists() for t in tiles if t['id']>=81):raise ValueError('all attention masks must finish first')
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());settings=BlockSettings(**c1['readout']);noise=NoiseConfig(**c1['nominal_construction_noise'])
    system=OpticalSystem(OpticsConfig(**c1['optics']),N=64,M=64,device='cuda');common=sample_draw(noise,system,make_generator(116000))
    rng=np.random.default_rng(114000);enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    modules={};rtn={};sources=[Path(__file__),ROOT/'scripts/compile_decoder_tiles.py',ROOT/'owc/candidate.py',ROOT/'owc/projection.py',
        ROOT/'owc/system.py',ROOT/'owc/noise.py',ROOT/'owc/config.py',ROOT/'owc/baselines.py',ROOT/'owc/layer_tiles.py',
        ROOT/'models/extract.py',ROOT/'models/swap.py',ROOT/'configs/candidate_c1.json']
    for n in names:
        wp=ROOT/f'data/matrices/smollm2/L15_{n}.pt';tp=ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[n]}_train.pt';sources.extend([wp,tp])
        W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();X=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
        blocks=[];boxes=[]
        for t in [t for t in tiles if t['name']==n]:
            i,r,c=t['id'],t['row'],t['col']
            if i<81:path=qrun/f'C_os8_device0_tile{i}.npy';phase=qrun/'all_phases.npy'
            else:
                phase=run/f'phase_tile{i}.npy';path=cache/f'C_os8_tile{i}.npy'
                if not path.exists():
                    with torch.no_grad():system.stack.phases.copy_(torch.from_numpy(np.load(phase)).to('cuda'))
                    draw=sample_draw(noise,system,make_generator(116000+i));draw=replace(draw,level_offsets=common.level_offsets,wavelength=common.wavelength)
                    with torch.no_grad():C=system.effective_matrix(draw,complex=True,chunk=8).cpu().numpy()
                    np.save(path,C)
            C=np.load(path);sources.extend([path,phase]);wt=W[r:r+64,c:c+64].double().numpy();ct=X[:,c:c+64]
            f=factory_calibration(C,enc,ct,ct@wt.T,settings)
            blocks.append(FrozenOpticalBlock(C,enc,f,settings,seed=184000+names.index(n)*10000+i));boxes.append((r,c,64,64))
        m,width=W.shape;modules[n]=TileProjection(blocks,boxes,width,m);rtn[n]=quantize_rtn(W,4,group_size=128)
    del system;torch.cuda.empty_cache()
    from models import extract as ex
    from models.swap import swapped,nll_from_ids,MatrixLinear
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test')
    result=dict(evidence='partial_layer_integrated_compiled_attention',scope='All four layer-15 attention projections; feed-forward projections and other layers remain digital',
                compiled_weights=884736,compiled_tiles=216,complete_decoder_layer=False,model_rows=[],hardware_measurements=0,
                new_compilation_specification=study['specification'])
    for label,swaps in [('Original',None),('INT4 attention',{n:MatrixLinear(w) for n,w in rtn.items()}),('Compiled attention + input/readout',modules)]:
        if swaps:
            with swapped(model,15,swaps):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        else:total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        ppl=math.exp(total/count);ppl0=result['model_rows'][0]['ppl'] if result['model_rows'] else ppl
        row=dict(name=label,ppl=ppl,delta_ppl=ppl-ppl0,predicted_tokens=count,windows=windows)
        if len(result['model_rows'])>=2:row['matches_attention_int4']=ppl<=result['model_rows'][1]['ppl']
        result['model_rows'].append(row);result['seconds']=time.time()-start
        result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)}
        (OUT/'layer_attention_preview.json').write_text(json.dumps(result,indent=2))
        print('ATTENTION PREVIEW',label,'PPL',ppl,'delta',ppl-ppl0,flush=True)
    print('FINISHED ATTENTION PREVIEW',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
