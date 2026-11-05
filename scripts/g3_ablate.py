"""Why does the G2 corner hurt G3? Re/Im balance of each compiled projection, then noise sources one group at a time.

    scripts/wsl python scripts/g3_ablate.py balance
    scripts/wsl python scripts/g3_ablate.py dynamic
    scripts/wsl python scripts/g3_ablate.py static [--draws 1]

Results go to runs/_g3/ablate_*.json, never reports/ (owc.report reads every reports/g3_*.json as gate evidence).
"""
import argparse, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import torch

from owc.g3 import N_CALIB, PROJECTIONS, find_layer_runs, main as g3_main, part_from_run
from owc.noise import PRESETS
from dataclasses import asdict

C = asdict(PRESETS["g2_corner"])
FULL = {k: v for k, v in C.items() if v != asdict(PRESETS["ideal"])[k]}
GROUPS = {
    "dynamic": {
        "all_dynamic": ["enc_bits", "photons", "read_noise", "adc_bits", "ref_phase_jitter"],
        "shot_read": ["photons", "read_noise"],
        "adc8": ["adc_bits"],
        "dac8": ["enc_bits"],
        "jitter": ["ref_phase_jitter"],
    },
    "static": {
        "plate_fab": ["etch_sigma", "level_offset", "edge_rounding"],
        "alignment": ["shift_px", "rotation_mrad", "gap_rel"],
        "wavelength": ["wavelength_drift"],
        "encoder_static": ["enc_amp_sigma", "enc_phase_sigma"],
        "ref_phase": ["ref_phase_sigma"],
    },
}


def balance():
    """RMS of Re and Im of the clean mode amplitudes on calibration activations, per projection."""
    import models.extract as ex

    runs = find_layer_runs(str(REPO / "runs"), "smollm2", 15, sweeps=["g3_layer"])
    for nm in PROJECTIONS:
        p = part_from_run(nm, runs[nm])
        X = ex.load_activations("smollm2", 15, ex.INPUT_KEY[nm], "train", n=N_CALIB).to(torch.float64)
        for i, t in enumerate(p.tiles):
            z = X[:, t["c0"]:t["c0"] + t["n"]]
            c = t["C"].to(torch.complex128)
            re, im = z @ c.real.T, z @ c.imag.T
            r, m = re.pow(2).mean().sqrt().item(), im.pow(2).mean().sqrt().item()
            print(f"{nm:10s} tile {i}: rms Re {r:.4e}  rms Im {m:.4e}  Im/Re {m / r:6.2f}", flush=True)


def run(kind, draws):
    out = REPO / "runs" / "_g3"
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, keys in GROUPS[kind].items():
        cfg = {k: C[k] for k in keys}
        f = out / f"ablate_{name}.json"
        g3_main(["--layer", "15", "--sweep", "g3_layer", "--noise", json.dumps(cfg), "--draws", str(draws),
                 "--tag", f"ablate_{name}", "--out", str(f)])
        e = json.loads(f.read_text())["layers"]["15"]
        rows[name] = e["delta"].get("optical_all_noisy")
        print(f"ABLATE {name}: {cfg} -> dPPL {rows[name]}", flush=True)
    print("SUMMARY", json.dumps(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["balance", "dynamic", "static"])
    ap.add_argument("--draws", type=int, default=1)
    a = ap.parse_args()
    balance() if a.what == "balance" else run(a.what, a.draws)
