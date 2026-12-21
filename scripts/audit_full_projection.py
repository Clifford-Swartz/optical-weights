"""Additional-input and language-model checks of the two complete projections.

No digital complement remains inside q_proj: every one of its 331,776 weights
is represented by a compiled optical transfer. Other model projections remain
digital. Factory calibration uses training vectors; no post-sum refitting.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from owc.candidate import BlockSettings,FrozenOpticalBlock,factory_calibration,encode
from owc.projection import TileProjection
from owc.baselines import quantize_rtn
from owc.levers import relative_error

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(kind,W,cal,settings,sources):
    boxes=[];blocks=[];energies=[];quadratures=[];mode_counts=[]
    def quadrature(C,enc,inputs):
        encoded=encode(torch.as_tensor(inputs),settings.input_bits).numpy()*enc
        mode=encoded@C.T
        return float(np.sum(mode.real**2)/np.sum(np.abs(mode)**2))
    if kind=='Tiled 64':
        path=OUT/'projection_tiled_compiled.json';study=json.loads(path.read_text())
        if study['completed_tiles']!=81 or len(study['rows'])!=16:raise ValueError('all tiled evaluations must finish first')
        run=ROOT/'runs/_projection_tiles'/study['experiment_key'];rng=np.random.default_rng(114000)
        enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02)
        for i,(r,c) in enumerate((r,c) for r in range(0,576,64) for c in range(0,576,64)):
            transfer=run/f'C_os8_device0_tile{i}.npy';C=np.load(transfer);sources.append(transfer)
            wt=W[r:r+64,c:c+64].double().numpy();ct=cal[:,c:c+64]
            factory=factory_calibration(C,enc,ct,ct@wt.T,settings)
            quadratures.append(quadrature(C,enc,ct));mode_counts.append(64)
            blocks.append(FrozenOpticalBlock(C,enc,factory,settings,seed=130000+i));boxes.append((r,c,64,64))
            energies.append(64*settings.photons*6.62607015e-34*299792458/(940e-9)/factory['eta_mode'])
    else:
        path=OUT/'projection_mono_compiled.json';study=json.loads(path.read_text())
        if not any(r['oversample']==8 for r in study['rows']):raise ValueError('monolith fine-grid evaluation incomplete')
        run=ROOT/'runs/_projection_monolith'/study['experiment_key'];transfer=run/'C_os8_constructed_0.npy'
        C=np.load(transfer);sources.append(transfer);rng=np.random.default_rng(124000)
        enc=(1+rng.normal(size=576)*.01)*np.exp(1j*rng.normal(size=576)*.02)
        factory=factory_calibration(C,enc,cal,cal@W.double().numpy().T,settings)
        quadratures.append(quadrature(C,enc,cal));mode_counts.append(576)
        blocks.append(FrozenOpticalBlock(C,enc,factory,settings,seed=132000));boxes.append((0,0,576,576))
        energies.append(576*settings.photons*6.62607015e-34*299792458/(940e-9)/factory['eta_mode'])
    sources.append(path)
    return TileProjection(blocks,boxes,576,576),dict(signal_source_joule_per_calibration_vector_floor=float(sum(energies)),
                                                   detected_quadrature_fraction=float(np.average(quadratures,weights=mode_counts)),
                                                   excludes='LO, routing/encoder loss, wall efficiency and electronics',
                                                   physical_readout='Serial tile launches; independent reference jitter per readout')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--skip-model',action='store_true');a=ap.parse_args()
    torch.set_num_threads(2);started=time.time();wp=ROOT/'data/matrices/smollm2/L15_q_proj.pt';tp=ROOT/'data/acts/smollm2/L15_attn_in_train.pt';vp=ROOT/'data/candidates/c1_fresh_validation.pt'
    W=torch.load(wp,map_location='cpu',weights_only=False)['W'].float();cal=torch.load(tp,map_location='cpu',weights_only=False)['X'][2304:4352].double().numpy()
    x=torch.load(vp,map_location='cpu',weights_only=False)['X'].float();target=x.double().numpy()@W.double().numpy().T
    W4=quantize_rtn(W,4,group_size=128);e4=relative_error(x.double().numpy()@W4.double().numpy().T,target)
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text());settings=BlockSettings(**c1['readout'])
    sources=[Path(__file__),wp,tp,vp,ROOT/'owc/projection.py',ROOT/'owc/candidate.py',ROOT/'configs/candidate_c1.json']
    result=dict(evidence='two_full_compiled_projection_additional_input_and_model_audit',matrix_shape=[576,576],
                optical_weight_fraction_of_q_proj=1.,heldout_vectors=len(x),int4_error=e4,rows=[],model=[],
                input_note='Additional validation positions used in C1 tile audit; never used to optimize these full-projection masks.',
                calibration=['train',2304,4352],hardware_measurements=0)
    def save():
        result['seconds']=time.time()-started;result['created_utc']=datetime.now(timezone.utc).isoformat()
        result['source_sha256']={str(p.relative_to(ROOT)):sha(p) for p in sources}
        (OUT/'projection_full_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    candidates={}
    for kind in ['Monolithic 576','Tiled 64']:
        module,power=build(kind,W,cal,settings,sources);errors=[]
        for repeat in range(4):
            for i,block in enumerate(module.blocks):block.reset_rng(134000+repeat*10000+i)
            with torch.no_grad():pred=module(x).double().numpy()
            errors.append(relative_error(pred,target))
        result['rows'].append(dict(name=kind,median_ratio=float(np.median(errors)/e4),
                                   dynamic_repeat_ratios=[v/e4 for v in errors],passes=float(np.median(errors))<=e4,**power))
        candidates[kind]=module;save();print('ADDITIONAL INPUTS',kind,'R',round(np.median(errors)/e4,4),flush=True)
    if a.skip_model:return
    from models import extract as ex
    from models.swap import swapped,nll_from_ids,MatrixLinear
    model,tok=ex.load_model('smollm2',device='cuda');ids=ex.wikitext2_ids(tok,'test')
    if ex.get_linear(model,15,'q_proj').bias is not None:raise ValueError('add the reference bias explicitly before evaluating')
    modules=[('Original',None),('INT4 full q_proj',MatrixLinear(W4)),*candidates.items()]
    for name,module in modules:
        if module:
            for i,block in enumerate(getattr(module,'blocks',[])):block.reset_rng(140000+i)
            with swapped(model,15,{'q_proj':module}):total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        else:total,count,windows=nll_from_ids(model,ids,seq_len=1024)
        ppl=math.exp(total/count);baseline=result['model'][0]['ppl'] if result['model'] else ppl
        result['model'].append(dict(name=name,ppl=ppl,delta_ppl=ppl-baseline,predicted_tokens=count,windows=windows))
        save();print('FULL PROJECTION MODEL',name,'PPL',ppl,'delta',ppl-baseline,flush=True)
    reference=result['model'][1]['ppl']
    for row in result['model'][2:]:row['matches_int4_q_proj_ppl']=row['ppl']<=reference
    save();print('FINISHED FULL PROJECTION AUDIT',round(result['seconds'],1),flush=True)


if __name__=='__main__':main()
