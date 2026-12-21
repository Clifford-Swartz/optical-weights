"""Make a CPU-runnable C1 package from the frozen artifacts, with no model download."""
from pathlib import Path
import hashlib
import json
import zipfile
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];BUNDLE=ROOT/'artifacts/candidate-c1';OUT=ROOT/'reports/system_levers'


def main():
    config=json.loads((BUNDLE/'candidate.json').read_text())
    source=ROOT/'owc/candidate.py';runtime=source.read_bytes()
    assert hashlib.sha256(runtime).hexdigest()==config['source_sha256']['owc/candidate.py']
    (BUNDLE/'runtime.py').write_bytes(runtime)
    fresh=torch.load(ROOT/'data/candidates/c1_fresh_validation.pt',map_location='cpu',weights_only=False)
    example=fresh['X'][:8,:64].numpy();np.save(BUNDLE/'example_input.npy',example)
    (BUNDLE/'run.py').write_text('''"""Run the frozen C1 assembly on CPU. Requires NumPy and PyTorch."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from runtime import BlockSettings,FrozenOpticalBlock

base=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--input',default=str(base/'example_input.npy'))
p.add_argument('--output',default=str(base/'output.npy'));p.add_argument('--seed',type=int,default=99000)
a=p.parse_args();torch.set_num_threads(2)
config=json.loads((base/'candidate.json').read_text());device=np.load(base/'assembled_device.npz')
calibration=json.loads((base/'factory_calibration.json').read_text())
block=FrozenOpticalBlock(device['C'],device['encoder_gain'],calibration,BlockSettings(**config['readout']),seed=a.seed)
x=np.load(a.input)
with torch.no_grad():y=block(torch.as_tensor(x,dtype=torch.float32)).numpy()
np.save(a.output,y)
print(json.dumps(dict(candidate='C1',input_shape=list(x.shape),output_shape=list(y.shape),
                      finite=bool(np.isfinite(y).all()),output=str(a.output),
                      scope='CPU simulation of one fixed 64-channel optical assembly; no hardware timing claim.')))
''')
    (BUNDLE/'HOW_TO_RUN.txt').write_text('''C1: frozen 64-channel optical block simulation

Requires Python, NumPy and PyTorch. The demo runs on CPU and downloads no model.
From this directory: python run.py
Or: python run.py --input your_vectors.npy --output predictions.npy
Input: a float array whose last dimension is 64. Output: the same leading dimensions and 64 channels.
Use --seed to choose the dynamic-noise stream. The assembled device and factory calibration stay fixed.

candidate.json specifies geometry, construction hypotheses, encoding, readout, calibration and audit.
phase_levels_seed0.npy contains four 64x64 masks with integer levels 0 through 15.
Seeds 1 and 2 are independent compilation replicas; the supplied assembled device is primary seed 0.
assembled_device.npz contains its simulated complex transfer and static encoder gains.
factory_calibration.json contains the frozen gain, ADC limit and photon normalization.
runtime.py computes the signed optical field and noisy homodyne/ADC readout without target weights.
target_matrix.npy and calibration_X.npy are reference/calibration artifacts, not runtime corrections.
example_input.npy holds eight fresh validation vectors for a quick executable example.

This is a scalar thin-plate simulation with assumed coherent signed-field encoding.
Hardware bandwidth, switching, saturation, plate thickness and wall power are not established.
The model integration in the report replaces one 64x64 tile of one projection; the rest is digital.
''')
    archive=BUNDLE.parent/'candidate-c1.zip'
    files=['candidate.json','runtime.py','run.py','HOW_TO_RUN.txt','example_input.npy','target_matrix.npy',
           'calibration_X.npy','phase_levels_seed0.npy','phase_levels_seed1.npy','phase_levels_seed2.npy',
           'assembled_device.npz','factory_calibration.json']
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in files:z.write(BUNDLE/name,'candidate-c1/'+name)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    result=dict(candidate='C1',archive=str(archive.relative_to(ROOT)),bytes=archive.stat().st_size,
                sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(files),
                runtime_matches_frozen_source=True)
    (OUT/'candidate_c1_package.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
