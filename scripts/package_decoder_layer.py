"""Freeze L1 masks, assembled transfers and CPU projection replays; no model download."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import torch
from owc.system import level_indices
from owc.layer_tiles import NAMES,INPUT_KEYS,tile_manifest

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


LOADER='''from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from runtime import BlockSettings,FrozenOpticalBlock
from projection_runtime import TileProjection

NAMES=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')

def load_modules(base=None,receiver='receiver_option',seed=182000,names=None):
    base=Path(__file__).resolve().parent if base is None else Path(base)
    config=json.loads((base/'candidate.json').read_text());C=np.load(base/'assembled_C.npy');enc=np.load(base/'encoder_gain.npy')
    records=json.loads((base/'factory_calibration.json').read_text())['tiles'];settings=BlockSettings(**config['receivers'][receiver])
    result={}
    for name in (NAMES if names is None else names):
        blocks=[];boxes=[]
        for i,record in enumerate(r for r in records if r['name']==name):
            cal=dict(record);cal['settings']=asdict(settings)
            cal['adc_limit']*=settings.adc_clip_rms/config['receivers']['primary']['adc_clip_rms']
            blocks.append(FrozenOpticalBlock(C[record['tile_id']],enc,cal,settings,seed=seed+NAMES.index(name)*10000+i))
            boxes.append((record['row'],record['col'],64,64))
        m,n=config['shapes'][name];result[name]=TileProjection(blocks,boxes,n,m)
    return result
'''


RUNNER='''from pathlib import Path
import argparse
import json
import numpy as np
import torch
from load_runtime import load_modules,NAMES

base=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--projection',choices=NAMES,default='down_proj')
p.add_argument('--receiver',choices=['primary','receiver_option'],default='receiver_option')
p.add_argument('--input');p.add_argument('--output',default=str(base/'output.npy'));p.add_argument('--seed',type=int,default=182000)
a=p.parse_args();torch.set_num_threads(2)
x=np.load(a.input or base/'examples'/f'{a.projection}.npy')
module=load_modules(base,a.receiver,a.seed,names=[a.projection])[a.projection]
with torch.no_grad():y=module(torch.as_tensor(x,dtype=torch.float32)).numpy()
np.save(a.output,y)
print(json.dumps(dict(candidate='L1',projection=a.projection,receiver=a.receiver,input_shape=list(x.shape),output_shape=list(y.shape),finite=bool(np.isfinite(y).all()),scope='CPU simulation; no hardware timing or whole-model inference claim')))
'''


def main():
    torch.set_num_threads(2);study=json.loads((OUT/'layer_compiled.json').read_text());audit=json.loads((OUT/'layer_audit_os8.json').read_text())
    variant=json.loads((OUT/'layer_receiver_variant.json').read_text());inv=json.loads((OUT/'layer_inventory.json').read_text())
    if not study.get('reference_transfers_complete') or len(audit['model_rows'])<4 or len(variant['model_rows'])!=3:raise ValueError('complete layer assessments required')
    run=ROOT/'runs/_decoder_tiles'/study['experiment_key'];old=json.loads((OUT/'projection_tiled_compiled.json').read_text())
    oldrun=ROOT/'runs/_projection_tiles'/old['experiment_key'];bundle=ROOT/'artifacts/candidate-l1'/study['experiment_key'];bundle.mkdir(parents=True,exist_ok=True)
    (bundle/'examples').mkdir(exist_ok=True);rawq=np.load(oldrun/'all_phases.npy');raw=[];transfers=[]
    for t in tile_manifest(inv['shapes']):
        i=t['id'];raw.append(rawq[i] if i<81 else np.load(run/f'phase_tile{i}.npy'))
        transfers.append(np.load(oldrun/f'C_os8_device0_tile{i}.npy' if i<81 else run/f'C_os8_tile{i}.npy'))
    np.save(bundle/'phase_levels.npy',level_indices(torch.from_numpy(np.stack(raw)),16).numpy())
    np.save(bundle/'assembled_C.npy',np.stack(transfers));rng=np.random.default_rng(114000)
    enc=(1+rng.normal(size=64)*.01)*np.exp(1j*rng.normal(size=64)*.02);np.save(bundle/'encoder_gain.npy',enc)
    (bundle/'runtime.py').write_bytes((ROOT/'owc/candidate.py').read_bytes());(bundle/'projection_runtime.py').write_bytes((ROOT/'owc/projection.py').read_bytes())
    (bundle/'factory_calibration.json').write_bytes((OUT/'layer_calibration_os8.json').read_bytes())
    protocol=json.loads((ROOT/'configs/decoder_layer_l1.json').read_text());option={k:v for k,v in protocol['receiver_option'].items() if k!='selection'}
    c1=json.loads((ROOT/'configs/candidate_c1.json').read_text())
    candidate=dict(id='L1',experiment_key=study['experiment_key'],role='Frozen software candidate for seven optical projections in one decoder layer',
                   model=audit.get('model_protocol',{}).get('model_repo',protocol['model']),layer=15,shapes=inv['shapes'],optics=c1['optics'],
                   construction_noise=c1['nominal_construction_noise'],encoder=c1['encoder'],calibration_vectors=[2304,4352],
                   assembly_protocol=dict(physical_encoder_seed=114000,global_process_and_wavelength_seed=116000,
                                          independent_tile_fabrication_seed='116000 + global tile id',isolated_optical_paths=True),
                   receivers=dict(primary=protocol['primary_receiver'],receiver_option=option),
                   calibrated_assembly=0,digital_weight_complement=False,post_sum_refitting=False,hardware_measurements=0,
                   primary_qualifies=all(r['passes'] for r in audit['matrix_rows']) and audit['model_rows'][3]['matches_layer_int4'],
                   receiver_option_qualifies=all(r['passes'] for r in variant['matrix_rows']) and all(r['matches_layer_int4'] for r in variant['model_rows']),
                   source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),OUT/'layer_audit_os8.json',OUT/'layer_receiver_variant.json',ROOT/'owc/candidate.py',ROOT/'owc/projection.py',ROOT/'configs/decoder_layer_l1.json',ROOT/'configs/candidate_c1.json']})
    (bundle/'candidate.json').write_text(json.dumps(candidate,indent=2));(bundle/'load_runtime.py').write_text(LOADER);(bundle/'run.py').write_text(RUNNER)
    for name in NAMES:
        x=torch.load(ROOT/f'data/acts/smollm2/L15_{INPUT_KEYS[name]}_eval.pt',map_location='cpu',weights_only=False)['X'][1024:1032].float().numpy()
        np.save(bundle/'examples'/f'{name}.npy',x)
    (bundle/'HOW_TO_RUN.txt').write_text('''L1: frozen seven-projection decoder-layer simulation

Requires Python, NumPy and PyTorch. No model download is needed for the projection demo.
Run: python run.py --projection down_proj --receiver receiver_option
Use --input vectors.npy --output result.npy for your own activation vectors.
The default demo input has eight vectors. Each projection uses its own documented input width.
load_runtime.load_modules() returns all seven projection modules for a host decoder.

This demo replays individual linear maps. Attention, normalization and nonlinearities must
be provided by the host model. The full-layer language-model assessment is in the repository.
assembled_C.npy contains one simulated assembled optical transfer per tile. Runtime performs
its noisy homodyne readout, scalar calibration and separate-readout electronic accumulation.
No target matrix, digital weight complement or fitted post-sum correction is used at runtime.

phase_levels.npy has shape (864,4,64,64), uint8 etch-phase indices 0..15 in global tile order.
They are phase levels, not a fabrication release or a material-specific etch-depth map.
The shapes and factory-calibration records identify each tile's projection, row and column.
The transfer cache retains the evaluated assembly; raw optimizer phases remain in the repo.

Primary receiver: 8-bit signed field, 8-bit ADC, 8x RMS half-range, 1000 mean signal photons.
Receiver option: 8-bit signed field, 10-bit ADC, 16x RMS half-range, same photon budget.
Option gains and photon normalization are identical; only ADC precision and range change.
Both assume coherent signed fields, per-vector physical normalization and stable reference light.
No optical routing, wall power, clock, saturation, plate thickness or production yield is established.
''')
    files=[p for p in sorted(bundle.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='manifest.json' and p.name!='output.npy']
    manifest=dict(candidate='L1',files={str(p.relative_to(bundle)):sha(p) for p in files},phase_shape=[864,4,64,64],transfer_shape=[864,64,64])
    (bundle/'manifest.json').write_text(json.dumps(manifest,indent=2));files.append(bundle/'manifest.json')
    archive=bundle.parent/f'candidate-l1-{study["experiment_key"]}.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,'candidate-l1/'+str(p.relative_to(bundle)))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    result=dict(candidate='L1',bundle=str(bundle.relative_to(ROOT)),archive=str(archive.relative_to(ROOT)),bytes=archive.stat().st_size,
                sha256=sha(archive),files=len(files),primary_qualifies=candidate['primary_qualifies'],receiver_option_qualifies=candidate['receiver_option_qualifies'],
                hardware_measurements=0,source_sha256=candidate['source_sha256'])
    (OUT/'layer_package.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
