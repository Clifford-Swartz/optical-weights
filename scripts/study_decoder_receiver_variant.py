"""A measured headroom option on frozen full-layer masks; no mask retraining.

The option (8-bit input, 10-bit ADC, 16x RMS half-range) was prespecified from
training-tune ideal-transfer controls before the compiled-layer test existed.
The original 8-bit receiver remains separately reported in the primary audit.
"""
from dataclasses import asdict,replace
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from owc.candidate import BlockSettings
from owc.layer_tiles import NAMES,INPUT_KEYS
from owc.levers import relative_error
from audit_decoder_layer import build,reset

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);start=time.time();sources=[Path(__file__),ROOT/'scripts/audit_decoder_layer.py',
       OUT/'layer_receiver_controls.json',OUT/'layer_audit_os8.json',ROOT/'owc/candidate.py',ROOT/'owc/projection.py',
       ROOT/'owc/layer_tiles.py',ROOT/'models/extract.py',ROOT/'models/swap.py',ROOT/'owc/baselines.py']
    settings=replace(BlockSettings(),adc_bits=10,adc_clip_rms=16);cal=[]
    modules,ideal,weights,reference,power=build(8,settings,sources,cal)
    primary=json.loads((OUT/'layer_audit_os8.json').read_text());baseline=primary['model_rows'][0]['ppl'];limit=primary['model_rows'][1]['ppl']
    result=dict(evidence='frozen_compiled_layer_receiver_option',new_masks=False,settings=asdict(settings),
                option_selected_from='Training-tune ideal-transfer sweep before compiled-layer test',
                baseline_ppl=baseline,int4_layer_ppl=limit,matrix_rows=[],model_rows=[],power=power,hardware_measurements=0)
    def save():
        result['seconds']=time.time()-start
        result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)}
        (OUT/'layer_receiver_variant.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    for name in NAMES:
        ep=ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[name]}_eval.pt';sources.append(ep)
        x=torch.load(ep,map_location='cpu',weights_only=False)['X'][1024:2048].float();target=x.double().numpy()@weights[name].double().numpy().T
        e4=relative_error(x.double().numpy()@reference[name].double().numpy().T,target);errors=[]
        for repeat in range(4):
            reset({name:modules[name]},182000+repeat*100000)
            with torch.no_grad():errors.append(relative_error(modules[name](x).double().numpy(),target))
        ratio=float(np.median(errors)/e4)
        result['matrix_rows'].append(dict(name=name,median_ratio=ratio,dynamic_repeat_ratios=[e/e4 for e in errors],passes=ratio<=1));save()
        print('RECEIVER VARIANT MATRIX',name,'R',round(ratio,5),flush=True)
    from models import extract as ex
    from models.swap import swapped,nll_from_ids
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test')
    for repeat in range(3):
        reset(modules,184000+repeat*100000)
        with swapped(model,15,modules):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        ppl=math.exp(total/count);row=dict(dynamic_repeat=repeat,ppl=ppl,delta_ppl=ppl-baseline,matches_layer_int4=ppl<=limit,
                                          predicted_tokens=count,windows=windows)
        result['model_rows'].append(row);save();print('RECEIVER VARIANT MODEL',repeat,'PPL',ppl,'delta',ppl-baseline,flush=True)
    print('FINISHED RECEIVER VARIANT',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
