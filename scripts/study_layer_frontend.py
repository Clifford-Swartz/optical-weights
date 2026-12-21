"""Layer inventory and optimistic full-layer I/O controls before glass compilation.

The ideal transfers are mathematical passive real matrices, not fabricated phase
masks. All optical reads retain independent noise before digital accumulation.
One 64-mode encoder's static errors are reused across the complete layer.
"""
from dataclasses import asdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from owc.layer_tiles import NAMES,INPUT_KEYS,tile_manifest,layer_resources,activation_modes
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration
from owc.projection import TileProjection
from owc.baselines import quantize_rtn

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def inventory():
    matrices={name:torch.load(ROOT/f'data/matrices/smollm2/L15_{name}.pt',map_location='cpu',weights_only=False)['W'].float() for name in NAMES}
    acts={key:torch.load(ROOT/f'data/acts/smollm2/L15_{key}_train.pt',map_location='cpu',weights_only=False)['X'].float() for key in set(INPUT_KEYS.values())}
    shapes={name:list(w.shape) for name,w in matrices.items()};manifest=tile_manifest(shapes)
    statistics={};cache={}
    for key,X in acts.items():
        stats=[]
        for c in range(0,X.shape[1],64):
            _,info=activation_modes(X[:2048,c:c+64],16);cache[(key,c)]=info;stats.append(info)
        statistics[key]=dict(shape=list(X.shape),median_rank99=float(np.median([s['rank_99'] for s in stats])),
                             maximum_rank99=max(s['rank_99'] for s in stats),
                             minimum_top16_energy=min(s['energy_fraction'] for s in stats))
    selection=[]
    for name in NAMES:
        tiles=[t for t in manifest if t['name']==name];W=matrices[name];X=acts[INPUT_KEYS[name]][:2048].double().numpy()
        energy=[]
        for t in tiles:
            r,c=t['row'],t['col'];target=X[:,c:c+64]@W[r:r+64,c:c+64].double().numpy().T
            energy.append(float(np.mean(target**2)))
        ranked=np.argsort(energy);chosen=[int(ranked[-1]),int(ranked[len(ranked)//2])]
        hard=max(range(len(tiles)),key=lambda i:(cache[(INPUT_KEYS[name],tiles[i]['col'])]['rank_99'],energy[i]))
        chosen.append(hard)
        for i in dict.fromkeys(chosen):selection.append(dict(**tiles[i],training_target_energy=energy[i],input_rank99=cache[(INPUT_KEYS[name],tiles[i]['col'])]['rank_99']))
    source=[Path(__file__),ROOT/'owc/layer_tiles.py']+[ROOT/f'data/matrices/smollm2/L15_{n}.pt' for n in NAMES]+[ROOT/f'data/acts/smollm2/L15_{k}_train.pt' for k in acts]
    result=dict(evidence='training_only_layer_inventory',shapes=shapes,resources=layer_resources(shapes),activation_structure=statistics,
                pilot_tiles=selection,selection_rule='Per projection: largest target energy, median target energy, highest input second-moment rank. Training vectors only.',
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in source})
    (OUT/'layer_inventory.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(resources=result['resources'],activation_structure=statistics,pilot_tiles=len(selection))))
    return result,matrices,acts


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--oracle',action='store_true');a=ap.parse_args();torch.set_num_threads(2);start=time.time()
    data,weights,acts=inventory()
    if not a.oracle:return
    from models import extract as ex
    from models.swap import swapped,nll_from_ids,MatrixLinear
    from audit_full_projection import build
    config=json.loads((ROOT/'configs/candidate_c1.json').read_text());settings=BlockSettings(**config['readout'])
    rng=np.random.default_rng(114000);encoder=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
    oracle={};rtn={};sources=[Path(__file__),OUT/'layer_inventory.json',ROOT/'owc/candidate.py',ROOT/'owc/projection.py']
    for name in NAMES:
        W=weights[name];m,n=W.shape;X=acts[INPUT_KEYS[name]][2304:4352].double().numpy();blocks=[];boxes=[]
        for t in [t for t in tile_manifest(data['shapes']) if t['name']==name]:
            r,c=t['row'],t['col'];wt=W[r:r+64,c:c+64].double().numpy();C=wt/max(float(np.linalg.norm(wt)),1e-30);cal=X[:,c:c+64]
            factory=factory_calibration(C,encoder,cal,cal@wt.T,settings)
            blocks.append(FrozenOpticalBlock(C,encoder,factory,settings,seed=160000+t['id']));boxes.append((r,c,64,64))
        oracle[name]=TileProjection(blocks,boxes,n,m);rtn[name]=MatrixLinear(quantize_rtn(W,4,group_size=128))
    q,_=build('Tiled 64',weights['q_proj'],acts['attn_in'][2304:4352].double().numpy(),settings,sources)
    hybrid=dict(oracle);hybrid['q_proj']=q
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test')
    result=dict(evidence='optimistic_full_decoder_layer_frontend_controls',settings=asdict(settings),rows=[],
                caveats=['Exact mathematical transfers except the explicitly compiled q_proj control; no other glass masks exist in this assay.',
                         'A shared 64-channel encoder and independent serial readout noise are modeled.',
                         'This is an I/O feasibility control, not an optical-layer candidate.'])
    for label,modules in [('Original',None),('INT4 all seven',rtn),('Ideal transfers + noisy I/O',oracle),('Compiled q + six ideal transfers',hybrid)]:
        if modules:
            for name,module in modules.items():
                for i,b in enumerate(getattr(module,'blocks',[])):b.reset_rng(162000+NAMES.index(name)*10000+i)
            with swapped(model,15,modules):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        else:total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        ppl=math.exp(total/count);baseline=result['rows'][0]['ppl'] if result['rows'] else ppl
        result['rows'].append(dict(name=label,ppl=ppl,delta_ppl=ppl-baseline,predicted_tokens=count,windows=windows))
        result['seconds']=time.time()-start;result['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in sources}
        (OUT/'layer_frontend_controls.json').write_text(json.dumps(result,indent=2));print('LAYER FRONTEND',label,'PPL',ppl,'delta',ppl-baseline,flush=True)
    reference=result['rows'][1]['ppl']
    for r in result['rows'][2:]:r['matches_layer_int4']=r['ppl']<=reference
    (OUT/'layer_frontend_controls.json').write_text(json.dumps(result,indent=2));print('FINISHED FRONTEND',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
