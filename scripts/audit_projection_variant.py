"""Language-model check of the fixed monolith with a 10-bit input operating mode."""
from dataclasses import replace
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch
from audit_full_projection import build
from owc.candidate import BlockSettings
from models import extract as ex
from models.swap import swapped,nll_from_ids

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--adc-bits',type=int,choices=[8,10],default=8);args=ap.parse_args()
    torch.set_num_threads(2);reference_path=OUT/'projection_full_audit.json';reference=json.loads(reference_path.read_text())
    if len(reference['model'])!=4:raise ValueError('primary model comparison must finish first')
    wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt'
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
    config=json.loads((ROOT/'configs/candidate_c1.json').read_text());settings=replace(BlockSettings(**config['readout']),input_bits=10,adc_bits=args.adc_bits)
    sources=[Path(__file__),reference_path,wp,tp,ROOT/'scripts/audit_full_projection.py',ROOT/'reports/system_levers/projection_envelope_mono.json']
    module,power=build('Monolithic 576',W,cal,settings,sources)
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test')
    total,count,windows=nll_from_ids(model,ids,seq_len=1024);baseline=math.exp(total/count)
    if abs(baseline-reference['model'][0]['ppl'])>1e-5:raise ValueError('model baseline drift')
    for i,block in enumerate(module.blocks):block.reset_rng(152000+i)
    with swapped(model,15,{'q_proj':module}):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
    ppl=math.exp(total/count);int4=reference['model'][1]['ppl']
    result=dict(name=f'Monolithic 576 / input10 ADC{args.adc_bits}',input_bits=10,adc_bits=args.adc_bits,photons=1000,
                ppl=ppl,baseline_ppl=baseline,delta_ppl=ppl-baseline,int4_full_q_proj_ppl=int4,
                matches_int4_q_proj_ppl=ppl<=int4,predicted_tokens=count,windows=windows,
                optical_weight_fraction_of_q_proj=1.,new_masks=False,
                operating_point_selected_on='Additional validation vectors; model test does not refit masks or calibration',
                hardware_measurements=0,**power,
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    filename='projection_model_variant.json' if args.adc_bits==8 else 'projection_model_variant_adc10.json'
    (OUT/filename).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'}))


if __name__=='__main__':main()
