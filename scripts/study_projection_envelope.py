"""Precision/exposure exploration on a fixed full-projection assembly, no new masks."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from audit_full_projection import build
from owc.candidate import BlockSettings
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['mono','tiled'],required=True);a=ap.parse_args();torch.set_num_threads(2)
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/candidates/c1_fresh_validation.pt'
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
    x=torch.load(vp,map_location='cpu',weights_only=False)['X'].float();target=x.double().numpy()@W.double().numpy().T
    w4=quantize_rtn(W,4,group_size=128).double().numpy();e4=relative_error(x.double().numpy()@w4.T,target)
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());settings=BlockSettings(**c1['readout'])
    sources=[Path(__file__),ROOT/'scripts/audit_full_projection.py',ROOT/'owc/candidate.py',wp,tp,vp]
    name='Monolithic 576' if a.kind=='mono' else 'Tiled 64'
    result=dict(evidence='fixed_assembly_full_projection_operating_envelope',architecture=name,rows=[],
                caveat='One frozen assembly, reused additional validation inputs. Exploratory operating points, not an independent model gate.')
    for bits in [8,10]:
        module,power=build(name,W,cal,replace(settings,input_bits=bits),sources)
        for adc in [8,10]:
            for photons in [1000,3000,10000]:
                for i,block in enumerate(module.blocks):
                    block.settings=replace(block.settings,adc_bits=adc,photons=photons);block.reset_rng(150000+i)
                with torch.no_grad():pred=module(x).double().numpy()
                error=relative_error(pred,target)
                result['rows'].append(dict(input_bits=bits,adc_bits=adc,photons=photons,int4_ratio=error/e4,passes=error<=e4))
                print('ENVELOPE',name,bits,adc,photons,'R',round(error/e4,4),flush=True)
    result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (OUT/f'projection_envelope_{a.kind}.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
