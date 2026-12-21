"""Dose and phase-jitter sensitivity of frozen glass and calibrated electronics.

This is operating-envelope exploration after the primary study, not a fresh
independent acceptance test. Masks, gains, input encoding and ADC ranges remain
frozen. Dynamic noise seeds are paired across the sweep.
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
    torch.set_num_threads(2);start=time.time();sources=[Path(__file__),ROOT/'scripts/audit_decoder_layer.py',OUT/'layer_audit_os8.json',
        OUT/'layer_receiver_variant.json',ROOT/'owc/candidate.py',ROOT/'owc/projection.py',ROOT/'owc/layer_tiles.py',ROOT/'models/extract.py',ROOT/'models/swap.py']
    base=replace(BlockSettings(),adc_bits=10,adc_clip_rms=16);cal=[];modules,_,weights,reference,_=build(8,base,sources,cal)
    primary=json.loads((OUT/'layer_audit_os8.json').read_text());ppl0=primary['model_rows'][0]['ppl'];limit=primary['model_rows'][1]['ppl']
    inputs={};targets={};e4={}
    for n in NAMES:
        ep=ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[n]}_eval.pt';sources.append(ep)
        inputs[n]=torch.load(ep,map_location='cpu',weights_only=False)['X'][1024:2048].float()
        targets[n]=inputs[n].double().numpy()@weights[n].double().numpy().T
        e4[n]=relative_error(inputs[n].double().numpy()@reference[n].double().numpy().T,targets[n])
    from models import extract as ex
    from models.swap import swapped,nll_from_ids
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test')
    variant=json.loads((OUT/'layer_receiver_variant.json').read_text())
    baseline=variant['model_rows'][0];ratios={r['name']:r['dynamic_repeat_ratios'][0] for r in variant['matrix_rows']}
    cached=dict(photons=1000,reference_jitter_rad=.02,equivalent_differential_path_sigma_nm=940*.02/(2*np.pi),
                matrix_ratios=ratios,all_matrix_gates_pass=max(ratios.values())<=1,ppl=baseline['ppl'],delta_ppl=baseline['delta_ppl'],
                matches_layer_int4=baseline['matches_layer_int4'],predicted_tokens=baseline['predicted_tokens'],windows=baseline['windows'],
                reused_from='Receiver-option dynamic repetition 0; identical settings and RNG seeds')
    result=dict(evidence='exploratory_frozen_decoder_layer_operating_envelope',base_settings=asdict(base),
                fixed_factory_photons=1000,mask_retraining=False,post_sum_refitting=False,baseline_ppl=ppl0,int4_layer_ppl=limit,
                exposure_assumption='Known receiver normalization preserves normalized ADC headroom when signal exposure changes; no hardware gain-switching speed or cost is inferred',
                sweep='Axial photon and jitter controls; low-photon/high-jitter combinations are not tested',
                rows=[cached],assemblies=1,dynamic_repetitions_per_point=1,hardware_measurements=0)
    for photons,jitter in [(10,.02),(30,.02),(100,.02),(300,.02),(3000,.02),(1000,.05),(1000,.1),(1000,.2)]:
        s=replace(base,photons=photons,reference_jitter_rad=jitter)
        for module in modules.values():
            for b in module.blocks:b.settings=s
            module.cpu()
        reset(modules,182000);ratios={}
        for n in NAMES:
            with torch.no_grad():ratios[n]=relative_error(modules[n](inputs[n]).double().numpy(),targets[n])/e4[n]
        reset(modules,184000)
        with swapped(model,15,modules):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        ppl=math.exp(total/count)
        row=dict(photons=photons,reference_jitter_rad=jitter,equivalent_differential_path_sigma_nm=940*jitter/(2*np.pi),
                 matrix_ratios=ratios,all_matrix_gates_pass=max(ratios.values())<=1,ppl=ppl,delta_ppl=ppl-ppl0,
                 matches_layer_int4=ppl<=limit,predicted_tokens=count,windows=windows)
        result['rows'].append(row);result['seconds']=time.time()-start
        result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in set(sources)}
        (OUT/'layer_operating_envelope.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print('LAYER ENVELOPE','photons',photons,'jitter',jitter,'Rmax',round(max(ratios.values()),4),'PPL',round(ppl,6),'model',ppl<=limit,flush=True)
    print('FINISHED ENVELOPE',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
