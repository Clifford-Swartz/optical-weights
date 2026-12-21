"""Run the delivered archive in isolation and compare it with the frozen runtime."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import numpy as np
import torch
from owc.candidate import FrozenOpticalBlock,BlockSettings

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/system_levers'


def main():
    meta=json.loads((OUT/'candidate_c1_package.json').read_text());archive=ROOT/meta['archive']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==meta['sha256']
    destination=ROOT/'runs/_candidate_c1'/('package_'+meta['sha256'][:12]);destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert all(name.startswith('candidate-c1/') and '..' not in Path(name).parts for name in z.namelist())
        z.extractall(destination)
    folder=destination/'candidate-c1';output=destination/'output.npy'
    execution=subprocess.run([sys.executable,str(folder/'run.py'),'--output',str(output)],capture_output=True,text=True,check=True)
    status=json.loads(execution.stdout);assert status['finite'] and status['output_shape']==[8,64]
    config=json.loads((folder/'candidate.json').read_text());cal=json.loads((folder/'factory_calibration.json').read_text())
    device=np.load(folder/'assembled_device.npz');block=FrozenOpticalBlock(device['C'],device['encoder_gain'],cal,BlockSettings(**config['readout']),seed=99000)
    with torch.no_grad():reference=block(torch.from_numpy(np.load(folder/'example_input.npy'))).numpy()
    actual=np.load(output);assert np.array_equal(actual,reference),'archive runtime differs from source runtime'
    result=dict(candidate='C1',archive_sha256=meta['sha256'],extracted_cli_passed=True,
                output_shape=list(actual.shape),runtime_output_exactly_matches_frozen_source=True,
                dependencies='NumPy and PyTorch; CPU; no model download',hardware_measurements=0)
    (OUT/'candidate_c1_package_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
