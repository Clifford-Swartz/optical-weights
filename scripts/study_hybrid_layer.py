"""Full WikiText-2 one-layer check of selected hybrid encoder hypotheses.

No fabrication/route/detector imperfections are included. Uses all seven existing
compiled layer-15 projections. Native model work runs only inside the owc WSL venv.
"""
import hashlib
import json
import math
from pathlib import Path
import time
import torch
from models import extract as ex
from models.swap import swapped,nll_from_ids
from owc.g3 import find_layer_runs,part_from_run
from owc.hybrid_input import build_hybrid_input

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/system_levers/hybrid_layer.json'


def main():
    torch.set_num_threads(2);started=time.time()
    model,tok=ex.load_model('smollm2',device='cuda')
    ids=ex.wikitext2_ids(tok,'test')
    runs=find_layer_runs(str(ROOT/'runs'),'smollm2',15,sweeps=['g3_layer'])
    parts={name:part_from_run(name,runs[name]) for name in ex.LINEAR_NAMES}
    weights={name:ex.get_linear_weight(model,15,name).cpu() for name in parts}
    bias={name:ex.get_linear(model,15,name).bias for name in parts}
    X={name:ex.load_activations('smollm2',15,ex.INPUT_KEY[name],'train',n=2048).cpu() for name in parts}
    def evaluate(mods=None):
        if mods:
            with swapped(model,15,mods): total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        else:total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        return math.exp(total/count),count,windows
    base,count,windows=evaluate()
    reference=json.loads((ROOT/'reports/g3_baselines.json').read_text())
    if reference['eval']['seq_len']!=1024 or reference['eval']['n_windows']!=windows:
        raise ValueError('historical INT4 reference protocol mismatch')
    if abs(base-reference['ppl_base'])>1e-3:
        raise ValueError('baseline drift: recompute INT4 reference before comparing')
    threshold=reference['layers']['15']['g3_threshold_delta']
    result=dict(evidence='new_one_layer_model_simulation',model='SmolLM2-135M',layer=15,
                baseline_ppl=base,int4_delta_ppl=threshold,predicted_tokens=count,windows=windows,seq_len=1024,
                results=[],caveats=['One layer, not all decoder layers.','No fabrication, routing, detector or phase noise.',
                                    'Fixed calibration-selected columns and tile gains; no holdout fitting.',
                                    'Sparse digital MAC counts are accounting, not a measured hardware efficiency.',
                                    'The original compiled glass is unchanged.'])
    def save():
        result['seconds']=time.time()-started
        result['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        result['module_sha256']=hashlib.sha256((ROOT/'owc/hybrid_input.py').read_bytes()).hexdigest()
        OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('BASELINE',base,'tokens',count,'INT4 delta',threshold,flush=True);save()
    for bits,fraction in [(0,0.),(4,0.),(6,0.),(6,.005),(4,.05)]:
        modules={};infos={}
        for name in parts:
            modules[name],infos[name]=build_hybrid_input(parts[name],weights[name],X[name],bits,fraction,bias[name])
        ppl,_,_=evaluate(modules)
        delta=ppl-base
        row=dict(bits=bits,bypass_fraction=fraction,ppl=ppl,delta_ppl=delta,passes_layer_int4=delta<=threshold,
                 projections=infos)
        result['results'].append(row);save()
        print('HYBRID',bits,fraction,'PPL',ppl,'delta',delta,'PASS',delta<=threshold,flush=True)
        del modules
    print('FINISHED hybrid layer',result['seconds'],flush=True)


if __name__=='__main__':main()
