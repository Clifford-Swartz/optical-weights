"""Alternative readout hypothesis on frozen full-projection tiles; no new masks."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from audit_full_projection import build
from owc.candidate import BlockSettings,FrozenOpticalBlock
from owc.analog_accum import AnalogTileProjection,integration_limits
from owc.levers import relative_error
from owc.baselines import quantize_rtn

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    torch.set_num_threads(2);wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/candidates/c1_fresh_validation.pt'
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float()
    cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
    x=torch.load(vp,map_location='cpu',weights_only=False)['X'].float();target=x.double().numpy()@W.double().numpy().T
    w4=quantize_rtn(W,4,group_size=128).double().numpy();e4=relative_error(x.double().numpy()@w4.T,target)
    config=json.loads((ROOT/'configs/candidate_c1.json').read_text());settings=BlockSettings(**config['readout']);sources=[Path(__file__),ROOT/'owc/analog_accum.py',ROOT/'scripts/audit_full_projection.py',wp,tp,vp]
    baseline,power=build('Tiled 64',W,cal,settings,sources)
    raw=[FrozenOpticalBlock(b.C,b.encoder_gain,b.calibration,replace(b.settings,adc_bits=0),seed=145000+i) for i,b in enumerate(baseline.blocks)]
    limits=integration_limits(raw,baseline.boxes,torch.from_numpy(cal).float(),clip_rms=8.)
    result=dict(evidence='analog_accumulation_readout_hypothesis_on_frozen_tiles',rows=[],
                optical_measurements=81,scalar_detector_samples=5184,baseline_scalar_adc_conversions=5184,
                alternative_scalar_adc_conversions=576,photons_per_tile_output=1000,
                caveats=['Assumes calibrated variable gain before integration; speed, energy and precision unmeasured.',
                         'Each optical measurement retains its shot/read noise and reference jitter.',
                         'Finite charge range clips every partial sum, including before later cancellation.',
                         'Integrator noise is an assumed fraction of final-output calibration RMS added per measurement.',
                         'Exploration reuses additional validation inputs; it is not an independent model gate.'])
    for fraction in [0.,.001,.005,.01,.02,.05]:
        module=AnalogTileProjection(raw,baseline.boxes,576,576,limits,adc_bits=8,noise_rms_fraction=fraction,seed=147000)
        for i,b in enumerate(module.blocks):b.reset_rng(145000+i)
        with torch.no_grad():pred=module(x).double().numpy()
        error=relative_error(pred,target)
        result['rows'].append(dict(integrator_noise_rms_fraction=fraction,int4_ratio=error/e4,
                                   passes=error<=e4,partial_saturation_fraction=module.last_saturation_fraction))
    result['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (OUT/'projection_analog.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['rows']))


if __name__=='__main__':main()
